#pragma once

#include "simulation/cell/chemistry/profile.h"

#include "simulation/cell/replication/repair/lesions.h"
#include "simulation/cell/expression/chromatin.h"
#include "simulation/cell/expression/variation.h"

#include "simulation/population/storage/chemistry/membrane.h"
#include "gpu/execution.h"
#include "simulation/cell/replication/repair/damage.h"
#include "simulation/primitives/stochastic/binomial.h"
#include "simulation/cell/fate/mitosis/progression.h"
#include "simulation/cell/mechanics/motion/directions.h"
#include "simulation/cell/metabolism/budget.h"
#include "simulation/cell/fate/checkpoints/entry.h"
#include "simulation/cell/replication/forks/progress.h"
#include "simulation/cell/fate/apoptosis/intrinsic.h"

namespace BioFVM
{
struct resident_chemistry
{
    const chemical_profile* profiles{};
    const chemical_species* species{};
    const chemical_reaction* reactions{};
    const chemical_term* terms{};
    real* amounts{};
    replication_state* replication{};
    unsigned int width{};
    chemical_flux* fluxes{};
    unsigned int flux_width{};
    double* removed{};
    unsigned int membrane_width{};
    bool distributed{};
    const chemical_regulator* regulators{};
    dna_damage_state* damage{};
    molecular_checkpoint* checkpoints{};
    replication_forks* forks{};
    intrinsic_apoptosis* apoptosis{};
    unsigned int* membrane_contacts{};
    protein_growth_state* growth{};
    maintenance_history* maintenance{};
    fork_recovery_state* fork_recovery{};
    const real* partition_shares{};
    production_variation_state* variation{};
    unsigned int variation_width{};
    const lesion_parameters* classes{};
    const repair_parameters* routes{};
    lesion_value* lesions{};
    unsigned int lesion_width{};

    PC_HOST_DEVICE lesion_value* counts(cell_slot slot) const
    {
        return lesions + static_cast<std::size_t>(slot) * lesion_width;
    }

    PC_HOST_DEVICE lesion_ledger ledger(cell_slot slot, const chemical_profile& p) const
    {
        return {classes + p.lesion_first, routes, counts(slot), p.lesion_end - p.lesion_first};
    }
    const chromatin_parameters* loci{};
    chromatin_state* chromatin{};
    unsigned int locus_width{};

    PC_HOST_DEVICE chromatin_state* occupancy(cell_slot slot) const
    {
        return chromatin + static_cast<std::size_t>(slot) * locus_width;
    }
    fork_label* labels{};
    fork_response_state* response{};
    fork_handoff_state* handoff{};
    real* dormant_origins{};
    replication_roundoff* roundoff{};
    mitotic_progression* mitosis{};

    PC_HOST_DEVICE replication_parameters round_parameters(cell_slot slot, const chemical_profile& profile) const
    {
        auto p = profile.replication;
        if (mitosis)
            p.target = mitosis[slot].target(profile.mitosis, p.target);
        return p;
    }

    PC_HOST_DEVICE bool record_extent(cell_slot slot, unsigned int column, real amount, real inverse_step) const
    {
        auto& value = flux(slot, column);
        value.rate += amount * inverse_step;
        value.extent += amount;
        return std::isfinite(value.rate) && std::isfinite(value.extent);
    }

    PC_HOST_DEVICE unsigned int* begin_contacts(cell_slot slot) const
    {
        if (!membrane_contacts)
            return nullptr;
        membrane_contacts[slot] = 0;
        return membrane_contacts + slot;
    }

    PC_HOST_DEVICE unsigned int removed_width() const
    {
        return width + membrane_width + (replication ? 2 : 0) + flux_width;
    }

    // A single column can receive hundreds of thousands of positive cell amounts.
    // Sum in double even when the per-cell pools are float.
    KOKKOS_FUNCTION void credit_removal(unsigned int column, double amount) const
    {
        accumulate(removed + column, amount, distributed);
    }

    KOKKOS_FUNCTION void record_membrane_loss(unsigned int substrate, real amount) const
    {
        if (removed && amount > 0)
            credit_removal(width + substrate, amount);
    }

    KOKKOS_FUNCTION void record_removal(cell_slot slot, unsigned int type, const intracellular_pools& membrane) const
    {
        if (!removed)
            return;
        for (unsigned int i = 0; i < width; ++i)
            if (const auto amount = internal(slot, i); amount > 0)
                credit_removal(i, amount);
        for (unsigned int i = 0; i < membrane_width; ++i)
            record_membrane_loss(i, membrane.row(slot)[i]);
        if (lesions)
            ledger(slot, profiles[type]).carriers([&](unsigned pool, unsigned low) {
                if (const auto extra = counts(slot)[low].count; extra > 0)
                    credit_removal(pool, real(extra));
            });
        auto offset = width + membrane_width;
        if (replication)
        {
            const auto& state = replication[slot];
            if (fork_recovery)
            {
                const auto& low = fork_recovery[slot].residual;
                const auto& p = profiles[type].forks.recovery;
                if (response)
                    for (unsigned i = 0; i < fork_parameters::auxiliary_count; ++i)
                        if (const auto remainder = response[slot].residual[i]; remainder > 0)
                            credit_removal(profiles[type].forks.auxiliary[i], remainder);
                if (low.nucleotide) credit_removal((p.membrane_free ? width : 0) + p.free_column, low.nucleotide);
                if (low.product) credit_removal(p.product_column, low.product);
                if (low.incorporated) credit_removal(offset, low.incorporated);
                if (low.analog) credit_removal(offset + 1, low.analog);
            }
            if (state.incorporated > 0)
                credit_removal(offset, state.incorporated);
            if (state.analog_incorporated > 0)
                credit_removal(offset + 1, state.analog_incorporated);
            offset += 2;
        }
        for (unsigned int i = 0; i < flux_width; ++i)
            if (const auto extent = flux(slot, i).extent; extent > 0)
                credit_removal(offset + i, extent);
    }

    PC_HOST_DEVICE chemical_flux& flux(cell_slot slot, unsigned int column) const
    {
        return fluxes[static_cast<std::size_t>(slot) * flux_width + column];
    }

    PC_HOST_DEVICE void clear_rates(cell_slot slot) const
    {
        for (unsigned int i = 0; i < flux_width; ++i)
            flux(slot, i).rate = 0;
    }

    explicit operator bool() const { return profiles != nullptr; }

    PC_HOST_DEVICE real& internal(cell_slot slot, unsigned int column) const
    {
        return amounts[static_cast<std::size_t>(slot) * width + column];
    }

    PC_HOST_DEVICE production_variation_state& variation_at(cell_slot slot, unsigned int column) const
    {
        return variation[static_cast<std::size_t>(slot) * variation_width + column];
    }

    PC_HOST_DEVICE real& pool(cell_slot slot, unsigned int index, const intracellular_pool_row& membrane) const
    {
        const auto& item = species[index];
        return item.membrane ? membrane.at(item.column) : internal(slot, item.column);
    }

    PC_HOST_DEVICE void reset_checkpoint(cell_slot slot, unsigned int type, unsigned int phase, real volume, real nuclear) const
    {
        if (!checkpoints)
            return;
        const auto& gate = profiles[type].checkpoint;
        checkpoints[slot] = phase == gate.phase ?
            molecular_checkpoint::seed(gate, internal(slot, gate.activity_column), volume, nuclear) : molecular_checkpoint{};
    }

    PC_HOST_DEVICE void enter_phase(cell_slot slot, unsigned int type, unsigned int phase, real volume, real nuclear) const
    {
        reset_checkpoint(slot, type, phase, volume, nuclear);
        if (mitosis && phase == profiles[type].mitosis.phase)
            mitosis[slot].enter(profiles[type].mitosis);
        if (replication && phase == profiles[type].replication.phase)
        {
            replication[slot].start_round();
            if (roundoff) roundoff[slot] = {};
        }
    }

    PC_HOST_DEVICE void stop_cycle(cell_slot slot) const
    {
        if (roundoff) roundoff[slot] = {};
        if (checkpoints)
            checkpoints[slot] = {};
    }

    // One draw per biological lifetime, independent of the substep at which
    // the enzyme first appears. Every division creates one new, unique ID.
    PC_HOST_DEVICE void start_lifetime(cell_slot slot, unsigned int type, unsigned int seed,
                                       gpu_cell_id birth, unsigned int sister) const
    {
        const auto draw = [=](unsigned int purpose) {
            const auto bits = cell_random_bits(seed, 0, birth, purpose, sister);
            return (double(bits >> 32) + 0.5) * 0x1.0p-32;
        };
        if (forks && profiles[type].forks.enabled())
            forks[slot].arm(draw(41));
        if (apoptosis)
            apoptosis[slot].arm(profiles[type].apoptosis, draw(42));
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, unsigned int phase, real volume,
                             unsigned int seed, gpu_cell_id id, real nuclear) const
    {
        if (!profiles)
            return;
        for (unsigned int col = 0; col < variation_width; ++col)
            variation_at(slot, col) = {};
        for (unsigned int col = 0; col < width; ++col)
            internal(slot, col) = 0;
        for (unsigned int col = 0; col < flux_width; ++col)
            flux(slot, col) = {};
        const auto& profile = profiles[type];
        for (unsigned int r = 0; variation_width && r < profile.reaction_count; ++r)
        {
            const auto& reaction = reactions[profile.reaction_first + r];
            if (reaction.variation.column == no_chemical_index)
                continue;
            auto& state = variation_at(slot, reaction.variation.column);
            state.start(reaction.variation, seed, id, 0, false, false, false, 0);
        }
        for (unsigned int i = 0; i < profile.species_count; ++i)
        {
            const auto& item = species[profile.species_first + i];
            if (!item.membrane)
                internal(slot, item.column) = item.initial;
        }
        if (mitosis)
            mitosis[slot] = mitotic_progression::seed(profile.mitosis, phase);
        if (replication)
        {
            const auto& parameters = profile.replication;
            replication[slot] = replication_state::seed(parameters, phase);
            if (roundoff) roundoff[slot] = {};
        }
        if (forks)
            forks[slot] = replication_forks::seed(profile.forks, phase == profile.replication.phase);
        for (unsigned int col = 0; col < locus_width; ++col) occupancy(slot)[col] = {};
        for (auto i = profile.locus_first; i < profile.locus_end; ++i)
        {
            const auto& p = loci[i];
            occupancy(slot)[p.column] = {p.reversible, p.persistent};
        }
        if (lesions)
        {
            for (unsigned i = 0; i < lesion_width; ++i) counts(slot)[i] = {};
            ledger(slot, profile).seed();
        }
        if (labels) labels[slot] = {};
        if (response) response[slot] = {};
        if (handoff) handoff[slot] = {};
        if (dormant_origins)
            dormant_origins[slot] = 0;
        if (fork_recovery)
            fork_recovery[slot] = {};
        if (apoptosis)
            apoptosis[slot] = {};
        if (growth)
            growth[slot] = {};
        if (maintenance)
            maintenance[slot] = {};
        begin_contacts(slot);
        start_lifetime(slot, type, seed, id, 0);
        if (damage)
            damage[slot] = {profile.damage.initial};
        reset_checkpoint(slot, type, phase, volume, nuclear);
    }

    // No new lifetime, volume split, protein draw or apoptosis reset on a failed division.
    PC_HOST_DEVICE void retain_genome(cell_slot slot, unsigned int type, unsigned int seed,
                                     gpu_cell_id id, std::uint64_t event) const
    {
        const auto& profile = profiles[type];
        replication[slot].start_round();
        if (roundoff) roundoff[slot] = {};
        for (auto i = profile.locus_first; i < profile.locus_end; ++i)
            occupancy(slot)[loci[i].column].covered = 0;
        const auto& f = profile.forks;
        if (!f.enabled()) return;
        if (f.loading.enabled())
            f.loading.unload(internal(slot, f.loading.free_column), internal(slot, f.loading.loaded_column));
        auto& sites = forks[slot];
        const auto missing = sites.inherited_bp + sites.unresolved_bp;
        sites = replication_forks::seed(f, false);
        sites.inherited_bp = missing;
        const auto bits = cell_random_bits(seed, event, id, 176, 0);
        sites.arm((double(bits >> 32) + 0.5) * 0x1.0p-32);
        if (labels) labels[slot] = {};
        if (dormant_origins) dormant_origins[slot] = 0;
        if (response) response[slot].retain_gaps();
        if (handoff) handoff[slot] = {};
        if (fork_recovery) fork_recovery[slot].finish();
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, unsigned int type,
                               unsigned int seed, gpu_cell_id birth) const
    {
        if (forks)
        {
            const auto& loading = profiles[type].forks.loading;
            if (loading.enabled())
                loading.unload(internal(from, loading.free_column), internal(from, loading.loaded_column));
        }
        for (unsigned int col = 0; col < width; ++col)
        {
            internal(to, col) = primitives::split_equally(internal(from, col));
        }
        if (profiles && profiles[type].partitions)
        {
            const auto& profile = profiles[type];
            for (unsigned int i = 0; i < profile.species_count; ++i)
            {
                const auto& pool = species[profile.species_first + i];
                const auto& rule = pool.partition;
                if (rule.group)
                {
                    auto& retained = internal(from, pool.column);
                    auto& daughter = internal(to, pool.column);
                    if (rule.mode == chemical_partition_mode::binomial || rule.mode == chemical_partition_mode::transcript)
                    {
                        const auto total = retained + daughter;
                        const auto molecules = static_cast<std::uint64_t>(
                            static_cast<double>(total) * molecules_per_fmol + 0.5);
                        const real share = rule.mode == chemical_partition_mode::transcript ? rule.fraction : real(0.5);
                        const auto retained_molecules = cell_binomial(molecules, share, seed, 0, birth,
                                                                     binomial_partition_purpose, rule.draw_key);
                        retained = real(static_cast<double>(retained_molecules) / molecules_per_fmol);
                        daughter = real(static_cast<double>(molecules - retained_molecules) / molecules_per_fmol);
                    }
                    else if (rule.mode == chemical_partition_mode::empirical)
                    {
                        const auto row = static_cast<unsigned int>(
                            cell_random(seed, 0, birth, empirical_partition_row_purpose, rule.draw_key) *
                            real(rule.share_count));
                        const auto safe_row = row < rule.share_count ? row : rule.share_count - 1;
                        const auto share = partition_shares[rule.share_first + safe_row * rule.pool_count +
                                                            rule.pool_order];
                        const bool reverse = cell_random(seed, 0, birth, empirical_partition_orientation_purpose,
                                                         rule.draw_key) < real(0.5);
                        rule.split(retained, daughter, share, reverse);
                    }
                    else
                        rule.split(retained, daughter, rule.fraction,
                                   cell_random(seed, 0, birth, 44, rule.group) < real(0.5));
                }
            }
        }
        for (unsigned int col = 0; col < flux_width; ++col)
        {
            auto& original = flux(from, col);
            flux(to, col) = {0, primitives::split_equally(original.extent)};
        }
        if (variation_width)
        {
            const auto& profile = profiles[type];
            for (unsigned int r = 0; r < profile.reaction_count; ++r)
            {
                const auto& reaction = reactions[profile.reaction_first + r];
                const auto column = reaction.variation.column;
                if (column == no_chemical_index)
                    continue;
                const auto old = variation_at(from, column);
                auto& parent_state = variation_at(from, column);
                auto& daughter_state = variation_at(to, column);
                parent_state.start(reaction.variation, seed, birth, 1, true, old.activity.active, true, old.capacity.z);
                daughter_state.start(reaction.variation, seed, birth, 0, true, old.activity.active, true, old.capacity.z);
            }
        }
        if (replication)
        {
            if (mitosis && profiles[type].mitosis.enabled())
            {
                const auto share = mitosis[from].split(mitosis[to]);
                replication[from].segregate(replication[to], share);
            }
            else
            {
                replication[from].split();
                replication[to] = replication[from];
                if (mitosis) mitosis[to] = {};
            }
            if (roundoff) roundoff[to] = roundoff[from] = {};
        }
        if (growth)
            growth[to] = growth[from].split();
        if (maintenance)
            maintenance[to] = maintenance[from];
        const bool reverse = forks && profiles[type].forks.enabled() && cell_random(seed, 0, birth, 43, 0) < real(0.5);
        if (damage)
        {
            const auto share = profiles[type].damage.daughter_fraction;
            damage[to] = damage[from].split(reverse ? real(1) - share : share);
        }
        if (forks)
            forks[to] = forks[from].split(profiles[type].forks, reverse);
        for (unsigned int col = 0; col < locus_width; ++col)
        {
            occupancy(from)[col].covered = 0;
            occupancy(to)[col] = occupancy(from)[col];
        }
        if (lesions)
        {
            for (unsigned i = 0; i < lesion_width; ++i) counts(to)[i] = {};
            auto current = ledger(from, profiles[type]);
            current.divide(counts(to), reverse);
            current.carriers([&](unsigned pool, unsigned low) {
                const double total = double(internal(from, pool)) + internal(to, pool);
                auto& remaining = counts(from)[low].count;
                counts(to)[low].count = remaining * (total > 0 ? internal(to, pool) / total : 0.5);
                remaining -= counts(to)[low].count;
            });
        }
        if (labels) labels[from] = labels[to] = {};
        if (dormant_origins)
            dormant_origins[from] = dormant_origins[to] = 0;
        if (fork_recovery)
        {
            const auto& repair = profiles[type].forks.recovery;
            const auto share = [&](unsigned int column) {
                if (column == no_chemical_index) return real(0.5);
                const auto sum = internal(from, column) + internal(to, column);
                return sum > 0 ? internal(to, column) / sum : real(0.5);
            };
            if (response) response[to] = response[from].split(profiles[type].forks, share);
            if (handoff) handoff[to] = handoff[from] = {};
            fork_recovery[from].finish();
            fork_recovery[to] = {};
            fork_recovery[to].residual = fork_recovery[from].residual.split(
                repair.membrane_free ? real(0.5) : share(repair.free_column), share(repair.product_column));
        }
        if (apoptosis)
        {
            // The per-lifetime structural target is renewed at cytokinesis.
            apoptosis[from] = {};
            apoptosis[to] = {};
        }
        start_lifetime(from, type, seed, birth, 1);
        start_lifetime(to, type, seed, birth, 0);
        begin_contacts(from);
        begin_contacts(to);
        if (checkpoints)
            checkpoints[to] = checkpoints[from];
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < width; ++col)
            internal(to, col) = internal(from, col);
        for (unsigned int col = 0; col < flux_width; ++col)
            flux(to, col) = flux(from, col);
        if (replication)
            replication[to] = replication[from];
        if (roundoff) roundoff[to] = roundoff[from];
        if (mitosis) mitosis[to] = mitosis[from];
        if (damage)
            damage[to] = damage[from];
        if (forks)
            forks[to] = forks[from];
        for (unsigned int col = 0; col < locus_width; ++col)
            occupancy(to)[col] = occupancy(from)[col];
        for (unsigned i = 0; i < lesion_width; ++i)
            counts(to)[i] = counts(from)[i];
        if (labels) labels[to] = labels[from];
        if (response) response[to] = response[from];
        if (handoff) handoff[to] = handoff[from];
        if (dormant_origins)
            dormant_origins[to] = dormant_origins[from];
        if (fork_recovery)
            fork_recovery[to] = fork_recovery[from];
        for (unsigned int col = 0; col < variation_width; ++col)
            variation_at(to, col) = variation_at(from, col);
        if (apoptosis)
            apoptosis[to] = apoptosis[from];
        if (growth)
            growth[to] = growth[from];
        if (maintenance)
            maintenance[to] = maintenance[from];
        if (membrane_contacts)
            membrane_contacts[to] = membrane_contacts[from];
        if (checkpoints)
            checkpoints[to] = checkpoints[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (roundoff) stream.replication_error(roundoff, count);
        if (width)
            stream.column(amounts, static_cast<std::size_t>(count) * width);
        if (replication)
            stream.column(replication, count);
        if (flux_width)
            stream.column(fluxes, static_cast<std::size_t>(count) * flux_width);
        if (removed)
            stream.removals(removed, removed_width());
        if (damage)
            stream.column(damage, count);
        if (checkpoints)
            stream.column(checkpoints, count);
        if (forks)
            stream.column(forks, count);
        if (apoptosis)
            stream.column(apoptosis, count);
        if (membrane_contacts)
            stream.column(membrane_contacts, count);
        if (growth)
            stream.column(growth, count);
        if (maintenance)
            stream.column(maintenance, count);
        if (chromatin) stream.column(chromatin, static_cast<std::size_t>(count) * locus_width);
        if (lesions) stream.column(lesions, static_cast<std::size_t>(count) * lesion_width);
        if (labels) stream.column(labels, count);
        if (response) stream.column(response, count);
        if (handoff) stream.column(handoff, count);
        if (dormant_origins)
            stream.column(dormant_origins, count);
        if (fork_recovery)
            stream.column(fork_recovery, count);
        if (mitosis) stream.column(mitosis, count);
        if (variation)
            stream.column(variation, static_cast<std::size_t>(count) * variation_width);
    }
};
}
