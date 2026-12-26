#pragma once

#include <cstdint>
#include <vector>
#include "simulation/cell/replication/forks/progress.h"

#include "simulation/production_target.h"
#include "simulation/cell/expression/chromatin.h"
#include "simulation/cell/fate/mitosis/progression.h"
#include "simulation/cell/replication/repair/damage.h"
#include "simulation/cell/fate/checkpoints/entry.h"
#include "simulation/cell/fate/apoptosis/intrinsic.h"
#include "simulation/cell/expression/variation.h"
#include "simulation/intracellular/records/profile.h"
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

template<class Row> struct column_snapshot
{
    using row_type = Row;
    bool enabled{};
    std::vector<Row> values;

    void resize(bool active, std::size_t count)
    {
        enabled = active;
        values.resize(active ? count : 0);
    }
};

struct resident_replication_forks_snapshot : column_snapshot<replication_forks>
{
    // Mitosis also uses these targets when no fork columns are allocated.
    std::vector<chemical_profile> profiles;
};

struct resident_fork_labels_snapshot : column_snapshot<fork_label>
{
    static constexpr std::uint32_t format = 0x4c424c31;
    static constexpr const char* label = "labels format";
};

struct resident_fork_response_snapshot : column_snapshot<fork_response_state>
{
    static constexpr std::uint32_t format = 0x46525303;
    static constexpr const char* label = "response format";
};

struct resident_fork_handoff_snapshot : column_snapshot<fork_handoff_state>
{
    static constexpr std::uint32_t format = 0x484f4601;
    static constexpr const char* label = "fork handoff format";
};

struct resident_dormant_origins_snapshot : column_snapshot<real>
{
    static constexpr std::uint32_t format = 0x444f5231;
    static constexpr const char* label = "dormant origin format";
};

struct resident_fork_recovery_snapshot : column_snapshot<fork_recovery_state>
{
    static constexpr std::uint32_t format = 0x46524b32;
    static constexpr const char* label = "fork recovery format";
};

struct resident_mitosis_snapshot : column_snapshot<mitotic_progression>
{
    static constexpr std::uint32_t format = 0x4d495401;
    static constexpr const char* label = "mitotic progression format";
};

struct resident_dna_damage_snapshot : column_snapshot<dna_damage_state> {};

struct resident_checkpoints_snapshot : column_snapshot<molecular_checkpoint> {};

struct resident_apoptosis_snapshot : column_snapshot<intrinsic_apoptosis> {};

struct resident_membrane_contacts_snapshot : column_snapshot<unsigned int> {};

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
