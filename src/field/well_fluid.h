#pragma once

#include "simulation/precision.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct liquid_event
{
    double step{}, withdraw_ml{}, evaporate_ml{}, add_ml{};
    bool return_sample{};
    std::vector<real> incoming; // Per substrate in its declared field units.
};

struct surface_gas
{
    unsigned int substrate;
    real equilibrium;
    double velocity_um_per_min;
};

struct fluid_program
{
    double area_um2{}, initial_ml{};
    std::vector<liquid_event> events;
    std::vector<double> field_units_per_mM;
    unsigned int layers = 1;
    std::vector<surface_gas> gases;

    bool enabled() const { return initial_ml > 0; }
};

struct fluid_transfer
{
    double before_ml{}, after_ml{}, withdrawn_ml{}, evaporated_ml{}, added_ml{};
    double retained_scale{}, added_scale{};

    static fluid_transfer prepare(double before, const liquid_event& event)
    {
        const auto withdrawal = event.withdraw_ml;
        const auto evaporation = event.evaporate_ml;
        const auto added = event.return_sample ? withdrawal : event.add_ml;
        const auto retained = before - withdrawal;
        const auto after = event.return_sample ? before : retained - evaporation + added;
        if (!(before > 0) || !(withdrawal >= 0 && withdrawal <= before) || !(evaporation >= 0 && evaporation <= retained) ||
            !(event.add_ml >= 0) || !std::isfinite(after) || !(after > 0) ||
            !(withdrawal > 0 || evaporation > 0 || added > 0) ||
            (event.return_sample && (withdrawal == 0 || event.add_ml != 0 || evaporation != 0)) ||
            (retained > 0 && retained == evaporation))
            throw std::invalid_argument("Invalid well_fluid withdrawal, evaporation, addition or dry interval");
        return {before, after, withdrawal, evaporation, added, event.return_sample ? 1 : retained / after,
                event.return_sample ? 0 : added / after};
    }
};

struct fluid_snapshot
{
    double volume_ml{}, area_um2{};
    std::size_t cursor{};
    double depth_um() const { return volume_ml * 1e12 / area_um2; }
};

// The cursor counts complete physical operations, independent of field count.
class well_fluid_state
{
    fluid_program program;
    double ml{};
    std::size_t cursor{};

public:
    void initialize(const fluid_program& input)
    {
        program = input;
        ml = input.initial_ml;
        cursor = 0;
    }

    const liquid_event* due(double step) const
    {
        return cursor < program.events.size() && program.events[cursor].step <= step ? &program.events[cursor] : nullptr;
    }

    fluid_snapshot capture() const { return {ml, program.area_um2, cursor}; }
    real inverse_capacity_ratio() const { return ml ? real(program.initial_ml / ml) : real(1); }
    real voxel_volume(real reference) const
    {
        return ml ? real(reference * (ml / program.initial_ml)) : reference;
    }

    fluid_transfer next() const { return fluid_transfer::prepare(ml, program.events.at(cursor)); }
    void commit(const fluid_transfer& transfer)
    {
        ml = transfer.after_ml;
        ++cursor;
    }

    void restore(std::size_t completed, double saved_ml)
    {
        if (completed > program.events.size()) throw std::runtime_error("Invalid checkpoint liquid cursor");
        ml = program.initial_ml;
        cursor = 0;
        while (cursor < completed) commit(next());
        if (ml != saved_ml) throw std::runtime_error("Checkpoint liquid amount differs from its schedule");
    }
};
}
