#include "simulation/population/phases.h"
#include "simulation/population/lifecycle/commit.h"
#include "phenotype_dispatch.h"
#include "gpu/algorithms.h"

#include <algorithm>

namespace BioFVM
{
gpu_resident_cells::gpu_resident_cells(gpu_field& source) : execution(source) {}
gpu_resident_cells::~gpu_resident_cells() = default;

void advance_phenotype(gpu_resident_cells& p, real phenotype_dt, real time)
{
    const auto blocks = resident_blocks(p.execution.work_rows);
    p.keys.reset();
    ++p.clocks.phenotype_epoch;
    if (p.sheet.law.reads_shape) sample_sheet_signals(p);
    update_phenotype_rows(p, phenotype_dt, time);
    release_removed_cell_metabolites(p);
    const auto select_events = [&](unsigned int mask) {
        select_rows<cell_slot>(nullptr, p.keys.moved_slots, p.keys.moved_count.data(), p.execution.work_rows,
                               resident_population_event{p.view, mask});
    };
    const auto pending = p.keys.removals();
    if (p.independent_events)
    {
        const bool reserve_pages = p.can_divide && p.execution.columns.paged();
        cell_slot reserved = 0;
        if (p.can_divide)
        {
            select_events(division_event);
            resident_reserve_births(p.view, p.keys.moved_count.data());
            if (reserve_pages)
            {
                // Reserve IDs first. Back every daughter row before the first
                // write, even when a single step crosses several page batches.
                reserved = resident_cell_count(p);
                p.execution.columns.resize(reserved, std::max(p.execution.work_rows, p.history.rows()));
            }
            resident_apply_births(static_cast<std::size_t>(blocks) * resident_block, p.view, p.execution.motion, p.clocks.phenotype_epoch,
                p.keys.moved_slots, p.keys.moved_count.data());
        }
        // New daughters cannot be marked for removal in their birth phase.
        // Scan the original prefix before updating the next launch size.
        select_events(removal_event);
        resident_index_removals(static_cast<std::size_t>(blocks) * resident_block, p.view, pending, p.keys.moved_count.data());
        resident_fill_vacancies(static_cast<std::size_t>(blocks) * resident_block, p.view, pending, p.keys.moved_count.data());
        if (p.execution.refresh_work_rows)
        {
            // Reserve-before-birth and post-compaction counts both join prior
            // stream work. Reuse whichever barrier this model already needs.
            const auto rows = reserve_pages ? reserved : resident_cell_count(p);
            if (!reserve_pages && p.execution.columns.paged())
                p.execution.columns.resize(rows, p.history.rows());
            p.execution.schedule(rows, p.view.runtime.capacity);
        }
    }
    else
    {
        select_events(division_event | removal_event | stop_attack_event);
        resident_commit_population(p.view, p.execution.motion, p.clocks.phenotype_epoch, true,
            pending, p.keys.moved_count.data());
    }
}
} // namespace BioFVM
