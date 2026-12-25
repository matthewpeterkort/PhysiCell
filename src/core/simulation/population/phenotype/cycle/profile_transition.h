#pragma once

#include "simulation/population_records.h"

namespace BioFVM
{
struct resident_volume_profile
{
    real fluid, nuclear, cytoplasmic, calcification;
};

struct resident_phenotype_profile
{
    real damage, repair, target_fluid, target_ratio;
};

struct resident_target_transitions
{
    unsigned int apoptosis, necrosis, lysis;
};

struct resident_profile_ids
{
    unsigned int volume, phenotype;
};

PC_HOST_DEVICE inline resident_profile_ids death_profiles(resident_entry entry,
    const resident_death& death, const resident_target_transitions& targets)
{
    if (entry == resident_entry::lysis)
        return {death.lysed_volume_profile, targets.lysis};
    return {death.volume_profile, entry == resident_entry::necrosis ? targets.necrosis : targets.apoptosis};
}
} // namespace BioFVM
