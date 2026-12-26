#pragma once

#include <vector>

#include "simulation/production_target.h"
#include "simulation/cell/expression/chromatin.h"
#include "simulation/cell/fate/mitosis/progression.h"
#include "simulation/cell/replication/repair/damage.h"
#include "simulation/cell/fate/checkpoints/entry.h"
#include "simulation/cell/fate/apoptosis/intrinsic.h"
#include "simulation/cell/expression/variation.h"
#include "simulation/intracellular/device/profile.h"
#include "simulation/cell/replication/state.h"

namespace BioFVM
{
struct resident_pools_snapshot
{
    std::vector<std::string> names;
    std::vector<real> values;
};

struct resident_fluxes_snapshot
{
    std::vector<std::string> names;
    std::vector<chemical_flux> values;
};

struct resident_lesions_snapshot
{
    std::vector<std::string> names;
    std::vector<lesion_value> values;
};

struct resident_production_variation_snapshot
{
    std::vector<production_target> targets;
    std::vector<production_variation_state> values;
};

struct resident_replication_snapshot
{
    bool enabled{};
    std::vector<replication_state> values;
    const replication_state& operator[](std::size_t slot) const { return values[slot]; }
};

struct resident_mitosis_snapshot
{
    bool enabled{};
    std::vector<mitotic_progression> values;
};

struct resident_dna_damage_snapshot
{
    bool enabled{};
    std::vector<dna_damage_state> values;
};

struct resident_checkpoints_snapshot
{
    bool enabled{};
    std::vector<molecular_checkpoint> values;
};

struct resident_apoptosis_snapshot
{
    bool enabled{};
    std::vector<intrinsic_apoptosis> values;
};

struct resident_membrane_contacts_snapshot
{
    bool enabled{};
    std::vector<unsigned int> values;
};

struct resident_chromatin_snapshot
{
    std::vector<std::string> names;
    std::vector<chromatin_state> values;
};

struct resident_removal_ledger_snapshot
{
    std::vector<double> values;
};
}
