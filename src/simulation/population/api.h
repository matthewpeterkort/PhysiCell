#pragma once

#include "simulation/lineage/records.h"
#include "simulation/population_records.h"
#include "simulation/population/lifecycle/seeding/initial_measurement.h"

#include <memory>
#include <span>

namespace BioFVM
{
struct Population_Setup;

struct gpu_field;
struct gpu_resident_cells;

struct resident_cells_deleter
{
    void operator()(gpu_resident_cells* cells) const noexcept;
};

using resident_cells_handle = std::unique_ptr<gpu_resident_cells, resident_cells_deleter>;

[[nodiscard]] resident_cells_handle make_resident_cells(gpu_field& field, const Population_Setup& initial,
                                                        cell_slot capacity);
bool advance_resident_cells(gpu_resident_cells&, double diffusion_dt, double phenotype_dt, double mechanics_dt, double time);
std::vector<lineage_event> drain_lineage_events(gpu_resident_cells&);
std::uint64_t insert_resident_cells(gpu_resident_cells&, std::span<const scheduled_cell>,
                                    std::span<const initial_measurement>);
cell_slot resident_cell_count(const gpu_resident_cells&);
void report_resident_state(const gpu_resident_cells&);
} // namespace BioFVM
