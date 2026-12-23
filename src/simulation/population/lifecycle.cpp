#include "lifecycle.h"
#include "mechanics/springs.h"
#include "phenotype/type_change.h"
#include "simulation/cell/motion.h"
#include "simulation/spatial/bin_membership.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace BioFVM
{
static KOKKOS_FUNCTION void resident_divide_cell(const resident_view& view, gpu_motion_step grids,
                                            std::uint64_t epoch, cell_slot slot,
                                            cell_slot daughter_slot, gpu_cell_id daughter_id)
{
    auto& parent = view.cells[slot];
    parent.divide = false;
    resident_disconnect(view, slot);
    auto& volume = view.volumes[slot];
    const auto orientation = view.orientation ? view.orientation[slot] : resident_direction{};
    const auto geometry = view.geometry_type ? view.geometry_type[slot] : parent.type;
    const gpu_division_input input{{orientation.axes[0], orientation.axes[1], orientation.axes[2]},
        view.mechanical_radius(slot), view.types[geometry].polarity, parent.id};
    const auto dimension = grids.diffusion_grid.dimension;
    const auto split = compute_division_displacement(input, view.seed, epoch, dimension);
    parent.total_volume *= real(0.5);
    volume.nuclear *= real(0.5);
    volume.fluid *= real(0.5);
    volume.nuclear_solid *= real(0.5);
    volume.cytoplasmic_solid *= real(0.5);
    if (view.nuclear_target)
        view.nuclear_target[slot] *= real(0.5);
    if (view.rupture_volume)
        view.rupture_volume[slot] *= real(0.5);
    parent.radius = pow(parent.total_volume / real(4.188790204786391), real(0.333333333333333333333));
    auto& daughter = view.cells[daughter_slot];
    daughter = parent;
    if (view.cytoplasmic_target)
        view.cytoplasmic_target[slot] *= real(0.5);
    if (view.internalized_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            view.internalized_at(slot)[s] *= real(0.5);
    resident_copy_columns(view, slot, daughter_slot);
    if (view.plate) view.plate[slot].divide(view.plate[daughter_slot], view.plate_types[parent.type]);
    if (view.extrusion) view.extrusion[daughter_slot] = view.extrusion[slot];
    if (view.footprints)
        view.footprints[slot].divide(view.footprints[daughter_slot], view.plate_types[parent.type].spreading,
                                    parent.total_volume, parent.radius, view.plate[slot].attached);
    view.intracellular.divide(slot, daughter_slot);
    view.chemistry.divide(slot, daughter_slot, parent.type, view.seed, daughter_id);
    view.lineage.divide(slot, daughter_slot, parent.id, daughter_id);
    view.metabolism.clear(daughter_slot);
    view.atp_rates.inherit(slot, daughter_slot);
    view.buffer.inherit(slot, daughter_slot);
    view.biosynthesis.inherit(slot, daughter_slot);
    view.rule_state.inherit(slot, daughter_slot);
    daughter.id = daughter_id;
    if (view.custom_width)
    {
        auto* parent_values = resident_custom(view, slot);
        auto* daughter_values = resident_custom(view, daughter_slot);
        for (unsigned int i = 0; i < view.custom_width; ++i)
        {
            if (view.conserved_custom[i])
                parent_values[i] *= real(0.5);
            daughter_values[i] = parent_values[i];
        }
    }
    if (view.spring_counts)
        view.spring_counts[daughter_slot] = 0;
    if (view.attacks)
    {
        view.attacks[slot].time = 0.0;
        view.attacks.seed(daughter_slot);
    }
    if (view.pressure)
        view.pressure[daughter_slot] = 0.0;
    if (view.nuclei)
    {
        view.nuclei[daughter_slot] = 1;
        if (view.chemistry.mitosis && view.chemistry.profiles[parent.type].mitosis.enabled())
        {
            view.nuclei[slot] = view.chemistry.mitosis[slot].units != 0;
            view.nuclei[daughter_slot] = view.chemistry.mitosis[daughter_slot].units != 0;
        }
    }
    daughter.remove = false;
    if (view.types[parent.type].asymmetric)
    {
        auto random = cell_random(view.seed, epoch, daughter.id, 13, 0);
        const auto* probabilities = view.asymmetric_probabilities + parent.type * view.types_count;
        real symmetric_adjustment = 0;
        if (view.rule_program.rates.offsets)
        {
            real total = 0;
            for (unsigned int type = 0; type < view.types_count; ++type)
                total += view.rule_value(slot, resident_behavior::asymmetric_division, type, probabilities[type]);
            symmetric_adjustment = Kokkos::max(real(0), total - real(1));
            const auto symmetric = view.rule_value(slot, resident_behavior::asymmetric_division, parent.type,
                                                   probabilities[parent.type]);
            if (symmetric_adjustment > symmetric + real(8) * std::numeric_limits<real>::epsilon())
                resident_set_bits(&view.control->exhausted, invalid_division_probabilities, view.distributed);
        }
        for (unsigned int type = 0; type < view.types_count; ++type)
        {
            auto probability = view.rule_value(slot, resident_behavior::asymmetric_division, type, probabilities[type]);
            if (type == parent.type)
                probability = Kokkos::max(real(0), probability - symmetric_adjustment);
            if (random <= probability)
            {
                if (type != parent.type)
                {
                    resident_change_type(view, daughter_slot, type);
                }
                break;
            }
            random -= probability;
        }
    }
    for (auto& velocity : daughter.previous_velocity)
        velocity = 0.0;
    if (view.orientation)
        random_unit_direction(cell_random(view.seed, epoch, daughter.id, 12, 0),
                              cell_random(view.seed, epoch, daughter.id, 12, 1), is_planar(dimension),
                              view.orientation[daughter_slot].axes);
    auto& parent_location = view.locations[slot];
    auto& daughter_location = view.locations[daughter_slot];
    const auto original = parent_location;
    daughter_location = parent_location;
    for (int axis = 0; axis < 3; ++axis)
    {
        move_coordinate(daughter_location.position[axis], split.displacement[axis]);
        move_coordinate(parent_location.position[axis], -real(0.5) * split.displacement[axis]);
    }
    if (view.well.grid)
    {
        if (!view.well.permits_move(view.frame, original.position, daughter_location.position)) daughter_location = original;
        if (!view.well.permits_move(view.frame, original.position, parent_location.position)) parent_location = original;
    }
    resident_rebin(view, daughter_location, daughter, grids);
    resident_rebin(view, parent_location, parent, grids);
    resident_append_to_bin(view, daughter_slot, daughter_location.mechanics_voxel);
    resident_commit_bin(view, slot);
}

// Selection is stable. Reserve the entire range once so daughter IDs, slots and
// random streams are independent of the order in which blocks execute.
void resident_reserve_births(resident_view view, const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_reserve_births", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        if (!view.control->exhausted)
        {
            view.control->reserve_daughters(view.capacity, *selected_count);
            view.control->population_events &= ~division_event;
        }
    });
}

void resident_apply_births(std::size_t work_items, resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                             const cell_slot* parents, const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_apply_births", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto births = *selected_count;
        const auto& control = *view.control;
        if (rank >= births || control.exhausted)
            return;
        resident_divide_cell(view, grids, epoch, parents[rank],
                             control.count - births + rank, control.next_id - births + rank);
    });
}

// The radix keys are dead during commit. Use them as a reverse index for
// pending removals so a displaced tail can still be removed in event order.
static KOKKOS_FUNCTION void resident_move_tail(const resident_view& view, cell_slot tail, cell_slot slot)
{
    if (view.custom_width)
    {
        auto* values = resident_custom(view, slot);
        const auto* tail_values = resident_custom(view, tail);
        for (unsigned int i = 0; i < view.custom_width; ++i)
            values[i] = tail_values[i];
    }
    view.cells[slot] = view.cells[tail];
    resident_copy_columns(view, tail, slot);
    view.metabolism.relocate(tail, slot);
    view.atp_rates.relocate(tail, slot);
    view.buffer.relocate(tail, slot);
    view.biosynthesis.relocate(tail, slot);
    if (view.plate) view.plate[slot] = view.plate[tail];
    if (view.extrusion) view.extrusion[slot] = view.extrusion[tail];
    if (view.footprints) view.footprints[slot] = view.footprints[tail];
    view.intracellular.relocate(tail, slot);
    view.chemistry.relocate(tail, slot);
    view.lineage.relocate(tail, slot);
    view.rule_state.relocate(tail, slot);
    if (view.nuclei)
        view.nuclei[slot] = view.nuclei[tail];
    if (view.pressure)
        view.pressure[slot] = view.pressure[tail];
    if (view.orientation)
        view.orientation[slot] = view.orientation[tail];
    view.locations[slot] = view.locations[tail];
}

// These removals are in ascending slot order. Rank i would normally take
// the cell at old_count - 1 - i. Store the inverse of that assignment.
void resident_index_removals(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_index_removals", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto removed = *selected_count;
        if (view.control->exhausted || rank >= removed)
            return;
        const auto slot = pending.slots[rank];
        view.lineage.record_loss(view.cells[slot].id);
        view.chemistry.record_removal(slot, view.cells[slot].type, view.intracellular);
        pending.indices[slot] = rank;
        if (rank == 0)
        {
            view.control->count -= removed;
            view.control->population_events = 0;
        }
    });
}

void resident_fill_vacancies(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_fill_vacancies", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto removed = *selected_count;
        if (view.control->exhausted || rank >= removed)
            return;
        const auto slot = pending.slots[rank];
        const auto keep = view.control->count;
        if (slot >= keep)
            return;

        // Only the retained prefix is written. Each missing slot follows a
        // disjoint chain through the immutable tail until it finds a survivor.
        // This produces the same permutation as sequential swap removal.
        // The old tail stays mapped until every vacancy is filled. The new
        // count bounds destinations only. The old count bounds every source.
        const auto last = keep + removed - 1;
        auto source = last - rank;
        while (view.cells[source].remove)
            source = last - pending.indices[source];
        resident_move_tail(view, source, slot);
    });
}

// Linked mechanics and swap-removal mutate state shared by multiple events.
void resident_commit_population(resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                                  bool divide, resident_removals pending,
                                                  const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_commit_population", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        auto& control = *view.control;
        const bool ordered_removals = !divide && selected_count;
        auto removal_count = ordered_removals ? *selected_count : control.interaction_removals;
        if (control.exhausted || !(ordered_removals ? removal_count : control.population_events))
            return;
        control.population_events = 0;
        auto* removals = pending.slots;
        if (!divide)
            for (cell_slot i = 0; i < removal_count; ++i)
            {
                const auto slot = removals[i];
                view.cells[slot].remove = true;
                pending.indices[slot] = i;
            }
        if (divide)
        {
            const auto events = *selected_count;
            for (cell_slot event = 0; event < events; ++event)
            {
                const auto row = removals[event];
                if (view.cells[row].attack_stop_pending)
                {
                    resident_stop_attack(view, row);
                    view.cells[row].attack_stop_pending = false;
                }
                if (view.cells[row].divide)
                {
                    if (!control.reserve_daughters(view.capacity, 1))
                        return;
                    resident_divide_cell(view, grids, epoch, row, control.count - 1, control.next_id - 1);
                }
            }
            removal_count = 0;
            for (cell_slot event = 0; event < events; ++event)
            {
                const auto row = removals[event];
                if (view.cells[row].remove)
                {
                    pending.indices[row] = removal_count;
                    removals[removal_count++] = row;
                }
            }
        }

        for (cell_slot i = 0; i < removal_count; ++i)
        {
            const auto slot = removals[i];
            view.lineage.record_loss(view.cells[slot].id);
            view.chemistry.record_removal(slot, view.cells[slot].type, view.intracellular);
            resident_disconnect(view, slot);
            resident_remove_from_bin(view, slot);
            const auto tail = --control.count;
            if (slot != tail)
            {
                if (view.cells[tail].remove)
                {
                    const auto tail_removal = pending.indices[tail];
                    removals[tail_removal] = slot;
                    pending.indices[slot] = tail_removal;
                }
                resident_relocate_edges(view, tail, slot);
                resident_move_tail(view, tail, slot);
                if (view.members)
                {
                    const auto member = view.members[tail];
                    view.members[slot] = member;
                    resident_replace_bin_slot(view, slot, member);
                }
            }
        }
    });
}
} // namespace BioFVM
