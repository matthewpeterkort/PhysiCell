#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/population/phenotype/interactions/rule_state.h"

namespace BioFVM
{
template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
class rule_program_storage
{
    template<template<class> class> friend struct rule_program_binding;
    Buffer<resident_rule> rules;
    Buffer<gpu_rule_signal> signals;
    Buffer<unsigned int> offsets;
    Buffer<rule_rate_binding> bindings;
};

template<template<class> class Buffer = device_buffer>
struct rule_program_binding
{
    using program_type = resident_rule_program;
    using storage_type = rule_program_storage<Buffer>;
    using view_type = resident_rule_program_view;

    static view_type bind(const program_type& program, storage_type& storage)
    {
        if (!program.enabled()) return {};
        const auto& rates = program.rates;
        if (!rates.bindings.empty() && rates.offsets.empty())
            throw std::invalid_argument("Missing rule rate offsets");
        return {storage.rules.upload(program.rules), storage.signals.upload(program.signals),
                {rates.bindings.empty() ? nullptr : storage.offsets.upload(rates.offsets),
                 storage.bindings.upload(rates.bindings)}, program.changes_exchange_parameters,
                program.changes_chemotaxis, program.changes_pair_strengths};
    }
};

struct rule_state_program
{
    const resident_rule_program& program;
    bool snapshots;

    bool enabled() const { return program.rate_width || program.contacts.width; }
};

template<template<class> class Buffer = device_buffer>
class rule_state_storage
{
    template<template<class> class> friend struct rule_state_binding;
    Buffer<unsigned int> contact_by_type;
    std::shared_ptr<const rule_rate_layout> layout;

  public:
    const auto& snapshot_layout() const { return layout; }
};

template<template<class> class Buffer = device_buffer>
struct rule_state_binding
{
    using program_type = rule_state_program;
    using storage_type = rule_state_storage<Buffer>;
    using view_type = resident_rule_state;

    template<class Columns>
    static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        view_type view{};
        storage.layout.reset();
        if (!input.enabled()) return view;
        const auto& program = input.program;
        const auto& contacts = program.contacts;
        if (contacts.width && contacts.by_type.empty())
            throw std::invalid_argument("Missing rule contact layout");
        if (program.rate_width && input.snapshots)
            storage.layout = std::make_shared<const rule_rate_layout>(program.rates);
        view.rate_width = program.rate_width;
        view.contact_width = contacts.width;
        if (view.rate_width)
            view.rates = columns.template allocate<real>(slots, false, view.rate_width);
        if (view.contact_width)
        {
            view.contacts = columns.template allocate<unsigned int>(slots, false, view.contact_width);
            view.contact_by_type = upload_table(storage.contact_by_type, contacts.by_type);
            view.live_contact = contacts.live;
            view.dead_contact = contacts.dead;
            view.apoptotic_contact = contacts.apoptotic;
            view.necrotic_contact = contacts.necrotic;
        }
        return view;
    }
};
}
