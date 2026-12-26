#pragma once

#include "simulation/primitives/reactions/kinetics.h"

#include "simulation/intracellular/records/reaction.h"
#include "simulation/cell/replication/repair/parameters.h"
#include "simulation/cell/expression/chromatin.h"
#include "gpu/host_device.h"
#include "simulation/primitives/regulation/factor_product.h"

#include <cmath>
#include <cstddef>

namespace BioFVM
{
// All reactions read the same pre-commit pools and local environment.
struct reaction_inputs
{
    const real* pools;
    real inverse_volume;
    const real* voxel;
    unsigned int voxels;
    real pressure, lesions, stress;
    unsigned int phase;
    bool quiescent{}, lacks_template{};
    real stalled{}, inherited{}, membrane_contacts{}, maintenance_shortfall{};

    unsigned long long generation{};
    const chromatin_state* chromatin{};
    const chromatin_parameters* loci{};
    const lesion_parameters* classes{};
    const lesion_value* damage_by_class{};
    real traction{};
    real unattached_units{}, chromosome_imbalance{}, missegregated_units{};
    real nuclear_scale{}, cytoplasmic_scale{};

    PC_HOST_DEVICE real signal(const chemical_regulator& input) const
    {
        switch (input.source)
        {
        case regulator_source::nuclear_species: return pools[input.index] * nuclear_scale;
        case regulator_source::cytoplasmic_species: return pools[input.index] * cytoplasmic_scale;
        case regulator_source::species: return pools[input.index] * inverse_volume;
        case regulator_source::substrate: return voxel ? voxel[static_cast<std::size_t>(input.index) * voxels] : 0;
        case regulator_source::pressure: return pressure;
        case regulator_source::membrane_contacts: return membrane_contacts;
        case regulator_source::basal_traction: return traction;
        case regulator_source::unattached_units: return unattached_units;
        case regulator_source::chromosome_imbalance: return chromosome_imbalance;
        case regulator_source::missegregated_units: return missegregated_units;
        case regulator_source::maintenance_shortfall: return maintenance_shortfall;
        case regulator_source::dna_damage: return lesions;
        case regulator_source::lesion: return real(damage_by_class[classes[input.index].column].count);
        case regulator_source::replication_stress: return stress;
        case regulator_source::stalled_forks: return stalled;
        case regulator_source::inherited_loci: return inherited;
        }
        return 0;
    }

    PC_HOST_DEVICE real modulation(const chemical_regulator* inputs, regulator_range range) const
    {
        return primitives::factor_product(inputs, range.first, range.end, *this);
    }

    PC_HOST_DEVICE real request(const chemical_reaction& reaction, const chemical_term* terms,
                                const chemical_regulator* inputs, real dt) const
    {
        if (lacks_template && (reaction.action == production_action::transcription || reaction.locus != no_chemical_index))
            return 0;
        if (reaction.generation != no_chemical_index && reaction.generation != generation)
            return 0;
        if (reaction.phase != no_chemical_index && reaction.phase != phase)
            return 0;
        if (reaction.cycle_state != reaction_cycle_state::any &&
            (reaction.cycle_state == reaction_cycle_state::quiescent) != quiescent)
            return 0;
        auto rate = reaction.rate;
        if (reaction.locus != no_chemical_index)
        {
            const auto& locus = loci[reaction.locus];
            rate *= chromatin[locus.column].expression(locus);
        }
        rate = primitives::reaction_rate(reaction, rate, terms, pools,
                                         {inverse_volume, nuclear_scale, cytoplasmic_scale});
        return rate * modulation(inputs, reaction.regulators) * dt;
    }
};
}
