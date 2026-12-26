#pragma once

#include <algorithm>

#include "simulation/contracts/binding.h"
#include "simulation/intracellular/program.h"
#include "simulation/intracellular/state/owners.h"

namespace BioFVM
{
template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
struct reaction_tables_storage
{
    Buffer<chemical_profile> profiles;
    Buffer<chemical_species> species;
    Buffer<chemical_reaction> reactions;
    Buffer<chemical_term> terms;
    Buffer<chemical_regulator> regulators;
    Buffer<real> shares;
};

template<template<class> class Buffer = device_buffer>
struct reaction_tables_binding
{
    using program_type = chemistry_program;
    using storage_type = reaction_tables_storage<Buffer>;
    using view_type = resident_reaction_tables;

    template<DeviceRecord T>
    static const T* optional(Buffer<T>& buffer, const std::vector<T>& table)
    {
        return table.empty() ? nullptr : upload_table(buffer, table);
    }

    static view_type bind(const program_type& program, storage_type& storage)
    {
        if (!program.enabled()) return {};
        return {upload_table(storage.profiles, program.profiles), optional(storage.species, program.species),
                optional(storage.reactions, program.reactions()), optional(storage.terms, program.terms()),
                optional(storage.regulators, program.regulators), optional(storage.shares, program.partition_shares)};
    }
};

template<template<class> class Buffer = device_buffer>
struct removal_ledger_storage
{
    Buffer<double> totals;
};

template<class B>
concept AccountingBinding = BorrowedDeviceView<typename B::view_type> &&
    requires(const typename B::layout_type& layout, typename B::storage_type& storage) {
        { layout.width() } -> std::same_as<unsigned>;
        { B::bind(layout, storage) } -> std::same_as<typename B::view_type>;
    };

template<template<class> class Buffer = device_buffer>
struct removal_ledger_binding
{
    using layout_type = removal_layout;
    using storage_type = removal_ledger_storage<Buffer>;
    using view_type = resident_removal_ledger;

    static view_type bind(const layout_type& layout, storage_type& storage)
    {
        view_type view;
        if (layout.enabled())
        {
            storage.totals.reserve(layout.width());
            storage.totals.zero_bytes();
            view.totals = storage.totals.data();
            view.distributed = layout.distributed;
            view.width = layout.width();
        }
        return view;
    }
};

struct lesion_program
{
    const std::vector<lesion_parameters>& classes;
    const std::vector<repair_parameters>& routes;
    const std::vector<std::string>& names;

    bool enabled() const
    {
        if (classes.empty() != names.empty() || (classes.empty() && !routes.empty()))
            throw std::logic_error("Incomplete lesion program");
        return !names.empty();
    }
};

template<template<class> class Buffer = device_buffer>
struct lesions_storage
{
    Buffer<lesion_parameters> classes;
    Buffer<repair_parameters> routes;
    std::vector<std::string> names;
};

template<template<class> class Buffer = device_buffer>
struct lesions_binding
{
    using program_type = lesion_program;
    using storage_type = lesions_storage<Buffer>;
    using view_type = resident_lesions;

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (!program.enabled()) return view;
        view.width = checked_range(0, program.names.size()).count;
        storage.names = program.names;
        view.classes = upload_table(storage.classes, program.classes);
        if (!program.routes.empty()) view.routes = upload_table(storage.routes, program.routes);
        view.rows = columns.template allocate<lesion_value>(slots, false, view.width);
        return view;
    }
};

struct replication_requirements
{
    bool enabled, roundoff;

    static replication_requirements resolve(const chemistry_program& program)
    {
        return {program.replicates, std::ranges::any_of(program.profiles, [](const auto& profile) {
            return profile.replication.target > 0 && !profile.forks.enabled();
        })};
    }
};

struct pools_storage
{
    std::vector<std::string> names;
};

struct pools_program
{
    const std::vector<std::string>& names;
    bool enabled() const { return !names.empty(); }
};

struct pools_binding
{
    using program_type = pools_program;
    using storage_type = pools_storage;
    using view_type = resident_pools;
    static_assert(DeviceRecord<real>);

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        view_type view;
        storage.names = program.names;
        view.width = checked_range(0, storage.names.size()).count;
        if (view.width) view.rows = columns.template allocate<real>(slots, false, view.width);
        return view;
    }
};

struct fluxes_storage
{
    std::vector<std::string> names;
};

struct fluxes_program
{
    const std::vector<std::string>& names;
    bool enabled() const { return !names.empty(); }
};

struct fluxes_binding
{
    using program_type = fluxes_program;
    using storage_type = fluxes_storage;
    using view_type = resident_fluxes;
    static_assert(DeviceRecord<chemical_flux>);

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        view_type view;
        storage.names = program.names;
        view.width = checked_range(0, storage.names.size()).count;
        if (view.width) view.rows = columns.template allocate<chemical_flux>(slots, false, view.width);
        return view;
    }
};

struct production_variation_storage
{
    std::vector<production_target> targets;
};

struct production_variation_program
{
    const std::vector<production_target>& targets;
    bool enabled() const { return !targets.empty(); }
};

struct production_variation_binding
{
    using program_type = production_variation_program;
    using storage_type = production_variation_storage;
    using view_type = resident_production_variation;
    static_assert(DeviceRecord<production_variation_state>);

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        view_type view;
        storage.targets = program.targets;
        view.width = checked_range(0, storage.targets.size()).count;
        if (view.width) view.rows = columns.template allocate<production_variation_state>(slots, false, view.width);
        return view;
    }
};

struct replication_binding
{
    using requirements_type = replication_requirements;
    using view_type = resident_replication;
    static_assert(DeviceRecord<replication_state>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required.enabled) view.rows = columns.template allocate<replication_state>(slots);
        if (required.roundoff) view.roundoff = columns.template allocate<replication_roundoff>(slots);
        return view;
    }
};

struct mitosis_binding
{
    using requirements_type = bool;
    using view_type = resident_mitosis;
    static_assert(DeviceRecord<mitotic_progression>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<mitotic_progression>(slots);
        return view;
    }
};

struct dna_damage_binding
{
    using requirements_type = bool;
    using view_type = resident_dna_damage;
    static_assert(DeviceRecord<dna_damage_state>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<dna_damage_state>(slots);
        return view;
    }
};

struct checkpoints_binding
{
    using requirements_type = bool;
    using view_type = resident_checkpoints;
    static_assert(DeviceRecord<molecular_checkpoint>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<molecular_checkpoint>(slots);
        return view;
    }
};

struct apoptosis_binding
{
    using requirements_type = bool;
    using view_type = resident_apoptosis;
    static_assert(DeviceRecord<intrinsic_apoptosis>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<intrinsic_apoptosis>(slots);
        return view;
    }
};

struct membrane_contacts_binding
{
    using requirements_type = bool;
    using view_type = resident_membrane_contacts;
    static_assert(DeviceRecord<unsigned int>);

    template<class Columns>
    static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required) view.rows = columns.template allocate<unsigned int>(slots);
        return view;
    }
};
}
