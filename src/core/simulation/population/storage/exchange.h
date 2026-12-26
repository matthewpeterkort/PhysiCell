#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/population/storage/profiles/rate_writer.h"
#include "simulation/population/phenotype/metabolism/internalized.h"
#include "simulation/intracellular/state/membrane.h"

namespace BioFVM
{
template<class T> class device_buffer;

struct substrate_program
{
    const std::vector<resident_substrate>& table;
    const std::vector<unsigned int>& indices;
    std::size_t types, rows;
    unsigned int width;
    bool snapshots;

    bool enabled() const
    {
        if (!width && table.empty() && indices.empty()) return false;
        if (!width || table.size() % width || table.size() / width < types)
            throw std::invalid_argument("Invalid substrate table width");
        if (!indices.empty() && (indices.size() != rows || table.size() / width == types))
            throw std::invalid_argument("Invalid substrate profile count");
        for (auto index : indices)
            if (index > table.size() / width)
                throw std::invalid_argument("Invalid substrate profile index");
        return !table.empty();
    }
};

template<template<class> class Buffer = device_buffer>
class substrates_storage
{
    template<template<class> class> friend struct substrates_binding;
    Buffer<resident_substrate> table;
    std::shared_ptr<const std::vector<resident_substrate>> profiles;

  public:
    const auto& layout() const { return profiles; }
};

template<template<class> class Buffer = device_buffer>
struct substrates_binding
{
    using program_type = substrate_program;
    using storage_type = substrates_storage<Buffer>;
    using view_type = resident_substrates;

    template<class Columns>
    static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if (!input.enabled()) return {};
        view_type view;
        view.width = input.width;
        view.table = upload_table(storage.table, input.table);
        storage.profiles.reset();
        if (input.table.size() / input.width > input.types)
        {
            view.indices = columns.template allocate<unsigned int>(slots);
            if (input.snapshots)
                storage.profiles = std::make_shared<const std::vector<resident_substrate>>(input.table);
        }
        return view;
    }
};

struct secretion_program
{
    const std::vector<unsigned char>& writable;
    unsigned int fields;
    bool enabled() const
    {
        if (writable.size() != fields) throw std::invalid_argument("Invalid secretion mask width");
        return std::any_of(writable.begin(), writable.end(), [](auto flag) { return flag; });
    }
};

template<template<class> class Buffer = device_buffer>
class secretion_storage
{
    template<template<class> class> friend struct secretion_binding;
    std::vector<rate_column> mirror;
    Buffer<rate_column> table;

    friend class resident_secretion_rates;
    real* column(unsigned int s) const { return mirror.at(s).values; }
};

template<template<class> class Buffer = device_buffer>
struct secretion_binding
{
    using program_type = secretion_program;
    using storage_type = secretion_storage<Buffer>;
    using view_type = resident_secretion_rates;

    template<class Columns>
    static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if (!input.enabled()) return {};
        view_type view;
        view.width = input.fields;
        storage.mirror.assign(input.fields, {});
        for (unsigned int s = 0; s < input.fields; ++s)
            if (input.writable[s]) storage.mirror[s].values = columns.template allocate<real>(slots);
        view.columns = upload_table(storage.table, storage.mirror);
        return view;
    }
};

struct rates_binding
{
    struct requirements_type
    {
        std::array<bool, resident_death_models> writable;
        bool host;
    };
    using view_type = resident_rates;

    template<class Columns>
    static view_type bind(const requirements_type& input, Columns& columns, cell_slot slots)
    {
        view_type view;
        for (unsigned int d = 0; d < resident_death_models; ++d)
            if (input.writable[d]) view.death[d] = columns.template allocate<real>(slots, input.host);
        return view;
    }
};

struct internalized_binding
{
    using requirements_type = unsigned int;
    using view_type = resident_internalized;
    template<class Columns>
    static view_type bind(const requirements_type& width, Columns& columns, cell_slot slots)
    {
        if (!width) return {};
        return {columns.template allocate<real>(slots, false, width), width};
    }
};

struct membrane_program
{
    const std::vector<resident_membrane>& layout;
    const std::vector<primitives::membrane_carrier>& carriers;
    std::size_t types;
    unsigned int width;

    bool enabled() const
    {
        if (layout.empty() && carriers.empty()) return false;
        if (!width || layout.empty() || layout.size() % width || layout.size() / width != types)
            throw std::invalid_argument("Invalid membrane dimensions");
        for (const auto& entry : layout)
        {
            if (entry.carrier_first > carriers.size() || entry.carrier_count > carriers.size() - entry.carrier_first)
                throw std::invalid_argument("Invalid membrane carrier range");
            if (entry.competitor_half > 0 && entry.competitor >= width)
                throw std::invalid_argument("Invalid membrane competitor");
        }
        for (const auto& carrier : carriers)
            if (carrier.competitor_half > 0 && carrier.competitor >= width)
                throw std::invalid_argument("Invalid carrier competitor");
        return true;
    }
};

template<template<class> class Buffer = device_buffer>
class intracellular_storage
{
    template<template<class> class> friend struct intracellular_binding;
    Buffer<resident_membrane> parameters;
    Buffer<primitives::membrane_carrier> carriers;
    std::vector<resident_membrane> retained;

  public:
    const auto& layout() const { return retained; }
    bool releases() const
    {
        return std::any_of(retained.begin(), retained.end(), [](const auto& entry) { return entry.release > 0; });
    }
};

template<template<class> class Buffer = device_buffer>
struct intracellular_binding
{
    using program_type = membrane_program;
    using storage_type = intracellular_storage<Buffer>;
    using view_type = resident_intracellular_pools;

    template<class Columns>
    static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if (!input.enabled()) return {};
        storage.retained = input.layout;
        const auto* parameters = upload_table(storage.parameters, input.layout);
        const auto* carriers = input.carriers.empty() ? nullptr : upload_table(storage.carriers, input.carriers);
        return {columns.template allocate<real>(slots, false, input.width), parameters, input.width, carriers};
    }
};
}
