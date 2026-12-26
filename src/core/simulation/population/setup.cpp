#include "phases.h"
#include "simulation/population/setup_data.h"
#include "storage/column_setup.h"
#include "simulation/mechanics/population/mechanics_setup.h"
#include "simulation/population/storage/profiles/setup.h"
#include "simulation/population/lifecycle/seeding/initialize.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct population_plan
{
    cell_slot count, capacity;
    unsigned int spring_degree;
    bool linked_mechanics;
    bool automatic_springs;
};

static void distribute_population(gpu_resident_cells& p)
{
    auto& devices = p.execution.field.devices;
    if (!devices.multiple())
        return;
    const auto spread = [&](auto&... columns) { (columns.distribute(devices), ...); };
    spread(p.cycle.profiles, p.kinematics.velocities);
    p.spatial.distribute(spread);
    p.keys.distribute(spread);
    p.springs.distribute(spread);
    p.attacks.distribute(spread);
    p.arbitration.distribute(spread);
    p.transport_workspace.distribute(spread);
    p.diagnostics.distribute(spread);
    p.history.distribute(spread);
}

static population_plan configure_population(gpu_resident_cells& p,
                                             const Population_Setup& initial, cell_slot capacity)
{
    const auto count = initial.generated_per_type ?
        initial.seed_types.size() * initial.generated_per_type : initial.locations.size();
    if (count > capacity || capacity == 0)
        throw std::invalid_argument("Invalid resident population capacity");
    p.execution.motion = initial.motion;
    p.sheet.law = initial.sheet;
    p.execution.spacing = initial.spacing;
    p.execution.spacing.section = p.execution.field.mesh.section();
    p.execution.voxel_volume = initial.voxel_volume;
    p.sample_clearance = !initial.plate.empty() && p.execution.field.column.layered() &&
        (std::any_of(initial.plate.begin(), initial.plate.end(), [](const auto& t) { return t.vertical || t.initial_gap_um > 0; }) ||
         std::any_of(initial.measurements.begin(), initial.measurements.end(), [](const auto& m) {
             return m.quantity == measured_quantity::plate_gap && m.value > 0;
         }));
    p.compact_snapshots = initial.observation.compact;
    p.report_phase_times = initial.observation.phase_times;
    p.report_shared_counters = initial.observation.shared_counters;
    const bool automatic_springs = initial.springs_enabled &&
        ((initial.spring_degree && initial.rule_program.changes_attachments) ||
         std::any_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.attachment_limit != 0 && type.attach_rate > 0.0;
        }) || std::any_of(initial.cells.begin(), initial.cells.end(), [&](const resident_cell& cell) {
            return cell.adhesion.limit() != 0 && initial.types[cell.type].attach_rate > 0.0;
        }));
    p.generic_spring_forces = automatic_springs || (initial.springs_enabled && initial.attacks_enabled);
    const auto spring_degree = (p.generic_spring_forces || initial.attacks_enabled)
        ? initial.spring_degree : 0u;
    const bool linked_mechanics = initial.linked_mechanics();
    p.spatial.implicit_mechanics_bins = initial.stencil_size == 0;
    p.spatial.mechanics_voxels = initial.mechanics_voxels;
    p.independent_events = !linked_mechanics && !spring_degree && !initial.attacks_enabled;
    p.can_divide = resident_division_possible(initial);
    return {static_cast<cell_slot>(count), capacity, spring_degree, linked_mechanics, automatic_springs};
}

static resident_view initialize_columns(gpu_resident_cells& p, const Population_Setup& initial,
                                        const population_plan& plan, std::span<const resident_type> types,
                                        const column_requirements& needs)
{
    p.execution.schedule(p.execution.columns.paged() ? plan.count : plan.capacity, plan.capacity);
    auto* cells = p.execution.columns.allocate<resident_cell_state>(plan.capacity);
    if (initial.observation.phase_times)
        std::clog << "CUDA volumes host_slots " << initial.host_volume_slots << " host_bytes "
                  << initial.host_volume_slots * sizeof(volume_components) << '\n';
    auto* locations = p.execution.columns.allocate<gpu_cell_location>(plan.capacity);
    if (!initial.locations.empty())
        upload_bytes(locations, initial.locations.data(), initial.locations.size() * sizeof(*locations));
    resident_view view{
        .cells = resident_cell_rows(cells),
        .locations = locations,
        .spatial = p.spatial.bind(),
        .runtime = p.execution.control.bind(plan.count, plan.capacity, initial.seed, p.execution.field.devices.multiple()),
        .cycle = p.cycle.bind(initial, types)
    };
    prepare_columns(p, view, initial, needs, {plan.spring_degree, plan.automatic_springs, initial.attacks_enabled});
    return view;
}

static void reserve_hybrid_scratch(gpu_resident_cells& p, const Population_Setup& initial)
{
    const bool metabolism = initial.metabolism.uses_hybrid_workspace();
    const bool buffer = p.execution.field.buffer.shared_response();
    p.transport_workspace.reserve(metabolism ? p.view.runtime.capacity : 0, p.support_footprint ? p.execution.field.p.nv : 0);
    if (p.report_shared_counters) p.diagnostics.reserve(metabolism, buffer);
}

static void reserve_event_scratch(gpu_resident_cells& p, const Population_Setup& initial)
{
    const auto capacity = p.view.runtime.capacity;
    resident_prepare_indices(p);
    if (initial.interactions_enabled)
        p.arbitration.reserve(capacity, {initial.types, initial.interaction_rates, initial.spring_degree,
                                        initial.attacks_enabled, initial.rule_program.changes_consumption},
                              initial.rule_program.changes_attack_rates);
}

resident_cells_handle make_resident_cells(gpu_field& field, const Population_Setup& initial,
                                          cell_slot capacity)
{
    resident_cells_handle population(new gpu_resident_cells(field));
    auto& p = *population;
    const auto plan = configure_population(p, initial, capacity);
    const column_requirements needs(initial, p.execution.field.p.ns);
    const auto can_die = std::any_of(needs.can_die.begin(), needs.can_die.end(), [](bool value) { return value; });
    p.execution.refresh_work_rows = p.independent_events && plan.capacity >= 65'536 &&
        (p.can_divide || can_die || !initial.insertion_types.empty());
    p.execution.columns.configure(plan.capacity, plan.count, p.execution.refresh_work_rows, initial.observation.phase_times);
    distribute_population(p);
    if (plan.linked_mechanics)
        p.spatial.initialize_membership(initial.membership, plan.count, plan.capacity, initial.generated_per_type != 0);

    resident_profile_tables profiles;
    const auto types = prepare_profile_types(initial, profiles);
    p.view = initialize_columns(p, initial, plan, types, needs);
    std::vector<resident_seed> seeds_by_type;
    seeds_by_type.reserve(initial.seed_types.size());
    for (const auto& cell : initial.seed_types)
        seeds_by_type.push_back(profiles.pack(cell));
    bind_profiles(p, initial, types, seeds_by_type, profiles);
    // Imported rows can introduce their own coefficients. Finish collecting
    // those profiles before publishing the tables to the device.
    if (!initial.generated_per_type)
        load_imports(p, initial, seeds_by_type, profiles);
    if (!initial.insertion_types.empty())
    {
        if (seeds_by_type.empty())
            for (const auto& cell : initial.insertion_types)
                seeds_by_type.push_back(profiles.pack(cell));
        p.cycle.insertion_seeds.upload(seeds_by_type);
    }
    profiles.upload(p);

    prepare_force_strengths(p, initial);
    prepare_interaction_reach(p, initial);
    reserve_mechanics_scratch(p);
    reserve_hybrid_scratch(p, initial);
    reserve_event_scratch(p, initial);
    try_stage_motion(p);
    p.execution.columns.check_growth_budget();
    if (initial.observation.phase_times)
    {
        p.execution.columns.report();
        const auto mechanics = plan.linked_mechanics ? "linked" : p.spatial.implicit_mechanics_bins ? "spatial" : "indexed";
        std::clog << "CUDA precision fp" << 8 * sizeof(real) << " state_bytes " << sizeof(resident_cell_state)
                  << " location_bytes " << sizeof(gpu_cell_location) << " volume_bytes " << sizeof(volume_components)
                  << " pair_bytes " << sizeof(resident_pair_cell) << '\n';
        std::clog << "CUDA population source " << (initial.generated_per_type ? "generated" : "imported")
                  << " mechanics " << mechanics << " can_divide " << p.can_divide << " can_die " << can_die
                  << " rate_columns "
                  << needs.rate_column_count() << '\n';
        std::clog << "CUDA scratch spatial_bytes " << p.keys.spatial_scratch.capacity()
                  << " voxel_sort_workspace_bytes " << p.keys.voxel_sort.bytes()
                  << " velocity_bytes " << p.kinematics.velocities.capacity() * sizeof(resident_velocity) << '\n';
    }
    if (initial.generated_per_type)
        generate_population(p, plan.count, initial.generated_per_type, seeds_by_type);
    return population;
}

void resident_cells_deleter::operator()(gpu_resident_cells* cells) const noexcept
{
    if (cells)
        cells->execution.columns.report_peak();
    delete cells;
}
} // namespace BioFVM
