#pragma once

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
        view_type view;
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
        if (program.tracks_forks) view.rows = columns.template allocate<replication_forks>(slots);
        return view;
    }
};

struct fork_labels_binding
{
    using requirements_type = bool;
    using view_type = resident_fork_labels;
    static_assert(DeviceRecord<fork_label>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<fork_label>(slots);
        return view;
    }
};

struct fork_response_binding
{
    using requirements_type = bool;
    using view_type = resident_fork_response;
    static_assert(DeviceRecord<fork_response_state>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<fork_response_state>(slots);
        return view;
    }
};

struct fork_handoff_binding
{
    using requirements_type = bool;
    using view_type = resident_fork_handoff;
    static_assert(DeviceRecord<fork_handoff_state>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<fork_handoff_state>(slots);
        return view;
    }
};

struct dormant_origins_binding
{
    using requirements_type = bool;
    using view_type = resident_dormant_origins;
    static_assert(DeviceRecord<real>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<real>(slots);
        return view;
    }
};

struct fork_recovery_binding
{
    using requirements_type = bool;
    using view_type = resident_fork_recovery;
    static_assert(DeviceRecord<fork_recovery_state>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<fork_recovery_state>(slots);
        return view;
    }
};
}
