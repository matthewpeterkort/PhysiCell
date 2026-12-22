#pragma once

#include "simulation/precision.h"
#include "extracellular_program.h"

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
    std::size_t ports{}; // One-based to share the same masks over a timed delivery.
};

struct surface_gas
{
    unsigned int substrate;
    real equilibrium;
    double velocity_um_per_min;
};

struct delivery_ports
{
    std::vector<double> withdrawal, addition, evaporation;
};

struct liquid_inlet
{
    unsigned int source;
    double fraction;
};

struct liquid_region
{
    unsigned int target;
    std::size_t first, end;
    double turnover_per_min;
};

struct fluid_program
{
    double area_um2{}, initial_ml{};
    std::vector<liquid_event> events;
    std::vector<double> field_units_per_mM;
    unsigned int layers = 1;
    std::vector<surface_gas> gases;
    extracellular_program chemistry;
    std::vector<delivery_ports> ports;
    std::vector<liquid_region> regions;
    std::vector<liquid_inlet> inlets;
    std::vector<double> column_fraction; // Fraction of initial fill, summed over z.

    double center_x{}, center_y{}, radius{}, dx{}, dy{}, grid_depth_um{}, xmin{}, ymin{};
    unsigned int wet_columns{};

    bool in_disk(double x, double y) const
    {
        const double u = x - center_x, v = y - center_y;
        return !radius || u * u + v * v <= radius * radius;
    }
    bool admits(double x, double y, int voxel) const
    {
        return column_fraction.empty() || (voxel >= 0 && column_fraction[voxel % column_fraction.size()] > 0 &&
                                           in_disk(x, y));
    }
    bool spatial() const { return !ports.empty() || !column_fraction.empty(); }
    double share(std::size_t voxel, std::size_t count) const
    {
        return column_fraction.empty() ? 1.0 / count : column_fraction[voxel % column_fraction.size()] / layers;
    }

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

    const fluid_program& definition() const { return program; }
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
