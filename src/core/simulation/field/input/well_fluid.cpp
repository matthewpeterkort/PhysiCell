#include "io/input/model_fields.h"
#include "well_fluid.h"
#include "well_geometry.h"
#include "extracellular_chemistry.h"
#include "physicell_api/well_generated.h"
#include "simulation/run/run_settings.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/field/host/liquid_delivery.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
namespace
{
double concentration_units(std::string_view units)
{
    if (units == "mM") return 1;
    if (units == "uM" || units == "µM" || units == "μM") return 1e3;
    if (units == "nM") return 1e6;
    throw std::invalid_argument("well_fluid requires mM, uM or nM substrates");
}

std::vector<double> delivery_shares(const std::vector<double>& values, double amount, const BioFVM::fluid_program& program,
                                    std::size_t count)
{
    if (values.empty()) return {};
    if (!(amount > 0) || values.size() != count)
        throw std::invalid_argument("well_fluid mask needs a positive volume and one entry per voxel");
    std::vector<double> shares(count);
    double total{}, correction{};
    for (std::size_t i = 0; i < count; ++i)
    {
        const double weight = values[i];
        if (weight < 0) throw std::invalid_argument("Negative well_fluid mask weight");
        shares[i] = weight * program.share(i, count);
        const auto term = shares[i] - correction;
        const auto sum = total + term;
        correction = (sum - total) - term;
        total = sum;
    }
    if (!std::isfinite(total) || !(total > 0))
        throw std::invalid_argument("well_fluid mask must cover wet voxels");
    for (auto& value : shares) value /= total;
    return shares;
}

void configure_flow(const Model_List<physicell_api::LiquidFlowT>& links, BioFVM::fluid_program& program, std::size_t count)
{
    struct region
    {
        double outgoing{}, incoming{};
        std::vector<BioFVM::liquid_inlet> inlets;
    };
    std::map<unsigned int, region> regions;
    for (const auto& link : links)
    {
        const auto source = checked_integer<std::size_t>(required(link->from_voxel, "from_voxel"));
        const auto target = checked_integer<std::size_t>(required(link->to_voxel, "to_voxel"));
        const auto flux = required(link->flux_um3_per_min, "flux_um3_per_min");
        if (source >= count || target >= count || source == target || !(flux > 0) ||
            program.share(source, count) == 0 || program.share(target, count) == 0)
            throw std::invalid_argument("A well circulation link requires positive flux between distinct wet voxels");
        auto& receiver = regions[static_cast<unsigned int>(target)];
        receiver.incoming += flux;
        receiver.inlets.push_back({static_cast<unsigned int>(source), flux});
        regions[static_cast<unsigned int>(source)].outgoing += flux;
    }
    for (auto& [voxel, region] : regions)
    {
        const double rate = region.incoming / (program.initial_ml * 1e12 * program.share(voxel, count));
        if (!std::isfinite(rate) || !(rate > 0) ||
            std::abs(region.incoming - region.outgoing) > region.incoming * 1e-12)
            throw std::invalid_argument("Well circulation must balance incoming and outgoing flux at every voxel");
        const auto start = program.inlets.size();
        for (const auto& inlet : region.inlets)
            program.inlets.push_back({inlet.source, inlet.fraction / region.incoming});
        program.regions.push_back({voxel, start, program.inlets.size(), rate});
    }
}
}

void configure_well_fluid(const physicell_api::WellFluidT* node, BioFVM::Microenvironment& field, const PhysiCell_Settings& settings)
{
    if (!node) return;

    if (!field.options.simulate_2D || !field.options.medium_schedule.empty() ||
        !field.options.fixed_faces.empty() || settings.time_units != "min" ||
        (settings.space_units != "micron" && settings.space_units != "um" && settings.space_units != "µm"))
        throw std::invalid_argument("well_fluid requires a planar well in minutes and microns without other medium sources");
    auto& program = field.options.fluid;
    const auto& mesh = field.mesh;
    const auto amount = required(node->initial_ml, "initial_ml");
    configure_well_geometry(node->geometry.get(), field, amount);
    for (const auto& units : field.density_units)
        program.field_units_per_mM.push_back(concentration_units(units));
    if (mesh.z_coordinates.size() != program.layers)
        throw std::invalid_argument("well_fluid layer count differs from the mesh");
    for (const auto& entry : node->surface_gases)
    {
        const auto field_id = field.find_density_index(required(entry->substrate, "substrate"));
        if (field_id < 0 || std::any_of(program.gases.begin(), program.gases.end(),
            [field_id](const auto& item) { return item.substrate == static_cast<unsigned int>(field_id); }))
            throw std::invalid_argument("Unknown or duplicate well_fluid gas field");
        const auto speed = required(entry->velocity_um_per_min, "velocity_um_per_min");
        const auto target = required(entry->equilibrium_mM, "equilibrium_mM") * program.field_units_per_mM[field_id];
        if (speed < 0 || !std::isfinite(speed) || !std::isfinite(target) || target < 0 || target > BioFVM::largest_real ||
            (target && !std::isnormal(BioFVM::real(target))))
            throw std::invalid_argument("Invalid well_fluid gas velocity or equilibrium");
        program.gases.push_back({static_cast<unsigned int>(field_id), BioFVM::real(target), speed});
    }
    configure_flow(node->circulation, program, mesh.voxel_count());
    configure_extracellular_chemistry(node->chemistry.get(), field);
    const double dt = settings.time_steps.diffusion;
    double current = amount;
    if (!node->has_events()) throw std::invalid_argument("missing required field events");
    for (const auto& row : node->events)
    {
        const double time = required(row->time, "time");
        const auto step = std::round(time / dt);
        if (time < 0 || time > settings.max_time || !std::isfinite(step) || std::abs(time / dt - step) > 1e-7 ||
            (!program.events.empty() && step <= program.events.back().step))
            throw std::invalid_argument("well_fluid events require ordered, distinct diffusion boundaries");
        BioFVM::liquid_event event{step, required(row->withdraw_ml, "withdraw_ml"), required(row->evaporate_ml, "evaporate_ml"),
                                   required(row->add_ml, "add_ml"), row->return_sample.value_or(false), {}};
        const auto duration = row->duration_min.value_or(0);
        const double ticks = duration ? std::round(duration / dt) : 1;
        if (!(ticks >= 1) || ticks > std::numeric_limits<unsigned int>::max() ||
            (duration && std::abs(duration / dt - ticks) > 1e-7) ||
            (step + ticks - 1) * dt > settings.max_time + 1e-7 * dt)
            throw std::invalid_argument("well_fluid duration must cover whole steps within the run");
        if (row->has_withdrawal_mask() || row->has_addition_mask() || row->has_evaporation_mask())
        {
            if ((row->has_withdrawal_mask() && row->withdrawal_mask.empty()) ||
                (row->has_addition_mask() && row->addition_mask.empty()) ||
                (row->has_evaporation_mask() && row->evaporation_mask.empty()))
                throw std::invalid_argument("well_fluid mask needs one entry per voxel");
            program.ports.push_back({
                delivery_shares(row->withdrawal_mask, event.withdraw_ml, program, mesh.voxel_count()),
                delivery_shares(row->addition_mask, event.add_ml, program, mesh.voxel_count()),
                delivery_shares(row->evaporation_mask, event.evaporate_ml, program, mesh.voxel_count())});
            event.ports = program.ports.size();
        }
        if (!row->has_fresh_mM()) throw std::invalid_argument("missing required field fresh_mM");
        const auto& mixture = row->fresh_mM;
        event.incoming.resize(field.number_of_densities());
        if (mixture.size() != (event.add_ml > 0 ? event.incoming.size() : 0))
            throw std::invalid_argument("well_fluid fresh_mM must specify all and only added substrates");
        for (const auto& value_entry : mixture)
        {
            const auto& name = value_entry->key;
            const auto& value = value_entry->value;
            const auto index = field.find_density_index(name);
            if (index < 0) throw std::invalid_argument("Unknown well_fluid substrate " + name);
            const auto c = required(value, "value") * program.field_units_per_mM[index];
            if (c < 0 || !std::isfinite(c) || c > BioFVM::largest_real || (c && !std::isnormal(BioFVM::real(c))))
                throw std::invalid_argument("Invalid well_fluid incoming concentration");
            event.incoming[index] = BioFVM::real(c);
        }
        event.withdraw_ml /= ticks;
        event.add_ml /= ticks;
        event.evaporate_ml /= ticks;
        for (unsigned int tick = 0; tick < static_cast<unsigned int>(ticks); ++tick)
        {
            event.step = step + tick;
            const auto transfer = BioFVM::fluid_transfer::prepare(current, event);
            if (event.ports)
                (void)BioFVM::liquid_delivery(program, mesh.voxel_count(), event, transfer);
            current = transfer.after_ml;
            if (!std::isnormal(BioFVM::real(current * 1e12 / mesh.voxel_count())) ||
                !std::isnormal(BioFVM::real(amount / current)) ||
                !std::isfinite(BioFVM::real(transfer.retained_scale)))
                throw std::invalid_argument("well_fluid fill exceeds selected precision");
            program.events.push_back(event);
        }
    }
}
}
