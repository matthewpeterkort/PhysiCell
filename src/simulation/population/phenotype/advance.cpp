#include "simulation/population/phases.h"
#include "simulation/population/lifecycle/commit.h"
#include "phenotype_dispatch.h"
#include "gpu/algorithms.h"

#include <algorithm>

namespace BioFVM
{
gpu_resident_cells::gpu_resident_cells(gpu_field& source) : field(source), columns(source.devices) {}
gpu_resident_cells::~gpu_resident_cells() = default;

void configure_resident_extensions(gpu_resident_cells& p, const extensions::Plan& plan)
{
    if (plan.configuration)
        p.extensions = std::make_unique<extensions::Devices>(*plan.configuration);
}

void advance_phenotype(gpu_resident_cells& p, real phenotype_dt, real time)
{
    const auto blocks = resident_blocks(p.work_rows);
    p.diffusion_index_dirty = true;
    ++p.phenotype_epoch;
    update_phenotype_rows(p, phenotype_dt, time);
    release_removed_cell_metabolites(p);
    const auto select_events = [&](unsigned int mask) {
        select_rows<cell_slot>(nullptr, p.moved_slots, p.moved_count.data(), p.work_rows,
                               resident_population_event{p.view, mask});
    };
    const resident_removals pending{p.moved_slots, p.bin_keys};
    if (p.independent_events)
    {
        const bool reserve_pages = p.can_divide && p.columns.paged();
        cell_slot reserved = 0;
        if (p.can_divide)
        {
            select_events(division_event);
            resident_reserve_births(p.view, p.moved_count.data());
            if (reserve_pages)
            {
                // Reserve IDs first. Back every daughter row before the first
                // write, even when a single step crosses several page batches.
                reserved = resident_cell_count(p);
                p.columns.resize(reserved, std::max(p.work_rows, p.contact_rows));
            }
            resident_apply_births(static_cast<std::size_t>(blocks) * resident_block, p.view, p.motion, p.phenotype_epoch,
                p.moved_slots, p.moved_count.data());
        }
        // New daughters cannot be marked for removal in their birth phase.
        // Scan the original prefix before updating the next launch size.
        select_events(removal_event);
        resident_index_removals(static_cast<std::size_t>(blocks) * resident_block, p.view, pending, p.moved_count.data());
        resident_fill_vacancies(static_cast<std::size_t>(blocks) * resident_block, p.view, pending, p.moved_count.data());
        if (p.refresh_work_rows)
        {
            // Reserve-before-birth and post-compaction counts both join prior
            // stream work. Reuse whichever barrier this model already needs.
            const auto rows = reserve_pages ? reserved : resident_cell_count(p);
            if (!reserve_pages && p.columns.paged())
                p.columns.resize(rows, p.contact_rows);
            schedule_population(p, rows, p.view.capacity);
        }
    }
    else
    {
        select_events(division_event | removal_event | stop_attack_event);
        resident_commit_population(p.view, p.motion, p.phenotype_epoch, true,
            pending, p.moved_count.data());
    }
}
} // namespace BioFVM
