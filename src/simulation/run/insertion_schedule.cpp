#include "insertion_schedule.h"

#include "simulation/cell/model/cell_definitions.h"
#include "io/checkpoint/input_fingerprint.h"
#include "io/input/initial_cell_csv.h"
#include "io/input/yaml_config.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup/resident_population.h"
#include "run_output.h"
#include "simulation/population/setup/cell_measurements.h"
#include "simulation/population/setup/plate_position.h"
#include "simulation/motion_grid.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace PhysiCell
{
using namespace BioFVM;

Insertion_Schedule Insertion_Schedule::load(Config_Node schedule, const Microenvironment& field,
                                            const Cell_Definitions& definitions, const PhysiCell_Settings& settings,
                                            checkpoint::Inputs* inputs)
{
    Insertion_Schedule result;
    if (!schedule)
        return result;
    const auto events = schedule.items();
    if (events.empty())
        return result;
    const auto& bounds = field.mesh.bounding_box;
    gpu_motion_grid grid{};
    grid.dimension = model_dimension(field.options.simulate_2D);
    set_grid_frame(grid, bounds.data());
    const auto dt = settings.time_steps.diffusion;
    const auto last_step = std::floor(std::nextafter(settings.max_time / dt,
        std::numeric_limits<double>::infinity()));
    for (const auto event : events)
    {
        const auto at = event.require("time").as_double();
        const auto step = std::ceil(std::nextafter(at / dt, 0.0));
        if (at < 0 || !std::isfinite(step) || step > last_step)
            throw std::invalid_argument("Scheduled cell time must be within the simulation horizon");
        const std::string path = event.require("positions").as_string();
        if (inputs)
            inputs->add(path);
        auto& item = result.batches.emplace_back(Batch{step, {}, {}});
        auto& batch = item.cells;
        std::size_t first = 0;
        const auto finish_row = [&] {
            if (item.measurements.size() == first)
                return;
            auto& definition = *definitions.ordered[batch.back().type];
            validate_measurements(std::span(item.measurements).subspan(first), definition,
                                  definition.phenotype.cycle.data.current_phase_index, field.mesh.dz * field.mesh.z_coordinates.size());
            first = item.measurements.size();
        };
        load_scheduled_positions_csv(path, [&](std::string_view name, const std::array<double, 3>& position) {
            finish_row();
            const auto* definition = definitions.find_loaded(std::string(name));
            if (!definition)
                throw std::invalid_argument("Unknown scheduled cell type " + std::string(name));
            const auto type = definitions.declared_index(definition->type);
            if (type < 0 || type > std::numeric_limits<resident_type_index>::max())
                throw std::invalid_argument("Scheduled cell type exceeds the resident type range");
            const auto point = model_cell_position(grid.dimension, position);
            if (!field.mesh.is_position_valid(point[0], point[1], point[2]))
                throw std::invalid_argument("Scheduled cell position lies outside the configured domain");
            scheduled_cell row{.position = {}, .type = static_cast<resident_type_index>(type)};
            for (int axis = 0; axis < 3; ++axis)
                row.position[axis] = import_coordinate(point[axis], bounds.data(), grid, axis);
            if (field.options.fluid.floor.wet_columns)
                plate_column(field.options.fluid, point[0], point[1], grid.frame, row.position);
            batch.push_back(row);
        }, [&](std::string_view label, double value) {
            if (label == "volume")
            {
                batch.back().total_volume = static_cast<real>(value);
                result.needs.measured_volume = true;
            }
            else
                append_measurement(item.measurements, *definitions.ordered[batch.back().type], batch.size() - 1, label, value);
        }, [&](std::size_t count) { batch.reserve(count); });
        finish_row();
        if (batch.empty())
            throw std::invalid_argument("Scheduled cell CSV contains no cells");
        if (batch.size() > std::numeric_limits<std::size_t>::max() - result.needs.count)
            throw std::length_error("Scheduled cell count overflows size_t");
        result.needs.count += batch.size();
    }
    std::stable_sort(result.batches.begin(), result.batches.end(),
        [](const auto& a, const auto& b) { return a.step < b.step; });
    return result;
}

void Insertion_Schedule::apply_due(Resident_Population& cells, double time, double dt, Run_Output& output)
{
    if (next == batches.size())
        return;
    const auto step = std::round(time / dt);
    while (next < batches.size() && batches[next].step <= step)
    {
        const auto first = cells.insert(batches[next].cells, batches[next].measurements);
        output.write_insertions(time, first, batches[next].cells.size());
        std::vector<scheduled_cell>{}.swap(batches[next].cells);
        std::vector<initial_measurement>{}.swap(batches[next].measurements);
        ++next;
    }
}

bool Insertion_Schedule::due_at(double time, double dt) const
{
    return next < batches.size() && batches[next].step == std::round(time / dt);
}

void Insertion_Schedule::transfer_cursor(checkpoint::Archive& archive, double time, double dt)
{
    if (batches.empty())
        return;
    archive.value(next);
    if (!archive.loading())
        return;
    const auto step = std::round(time / dt);
    const auto due = std::lower_bound(batches.begin(), batches.end(), step,
        [](const Batch& batch, double boundary) { return batch.step < boundary; });
    if (next != static_cast<std::uint64_t>(due - batches.begin()))
        throw std::runtime_error("Invalid checkpoint scheduled insertion cursor");
    for (auto batch = batches.begin(); batch != due; ++batch)
    {
        std::vector<scheduled_cell>{}.swap(batch->cells);
        std::vector<initial_measurement>{}.swap(batch->measurements);
    }
}
}
