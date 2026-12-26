#pragma once

#include "simulation/intracellular/storage/column.h"
#include "simulation/contracts/binding.h"
#include "simulation/intracellular/program.h"
#include "simulation/intracellular/state/replication_forks.h"
#include "simulation/intracellular/state/fork_recovery.h"

namespace BioFVM
{
struct replication_forks_storage
{
    std::vector<chemical_profile> profiles;
};

struct replication_forks_binding
{
    using program_type = chemistry_program;
    using storage_type = replication_forks_storage;
    using view_type = resident_replication_forks;
    static_assert(DeviceRecord<replication_forks>);

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if ((program.tracks_handoff && !program.tracks_response) ||
            (program.tracks_response && !program.tracks_fork_recovery) ||
            (!program.tracks_forks && (program.tracks_labels || program.tracks_dormant_origins ||
                                       program.tracks_fork_recovery)))
            throw std::logic_error("Incomplete fork program");
        if (program.tracks_forks || program.tracks_mitosis)
        {
            if (!program.enabled()) throw std::logic_error("Missing genome profiles");
            storage.profiles = program.profiles;
        }
        else storage.profiles.clear();
        return column_binding<view_type>::bind(program.tracks_forks, columns, slots);
    }
};

using fork_labels_binding = column_binding<resident_fork_labels>;
using fork_response_binding = column_binding<resident_fork_response>;
using fork_handoff_binding = column_binding<resident_fork_handoff>;
using dormant_origins_binding = column_binding<resident_dormant_origins>;
using fork_recovery_binding = column_binding<resident_fork_recovery>;
}
