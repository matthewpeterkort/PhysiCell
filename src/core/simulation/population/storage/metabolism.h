#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/population/phenotype/metabolism/atp.h"
#include "simulation/population/phenotype/metabolism/biosynthesis.h"
#include "simulation/population/phenotype/metabolism/buffer.h"
#include "simulation/population/phenotype/metabolism/hypoxia.h"
#include "simulation/population/phenotype/metabolism/oxidation.h"

namespace BioFVM
{
template<class T> class device_buffer;

struct flux_program
{
    const std::vector<metabolic_column>& columns;
    const std::vector<michaelis_menten>& kinetics;
    const std::vector<product_release>& yields;
    std::size_t types;
    unsigned int fields;

    bool enabled() const
    {
        if (columns.empty() && kinetics.empty() && yields.empty()) return false;
        if (!types || columns.empty() || kinetics.size() % types || kinetics.size() / types != columns.size())
            throw std::invalid_argument("Invalid metabolic kinetics dimensions");
        std::size_t products = 0;
        for (const auto& column : columns)
        {
            if (column.substrate >= fields ||
                (column.paired_column != no_metabolic_column && column.paired_column >= columns.size()))
                throw std::invalid_argument("Invalid metabolic column");
            products += column.direction == metabolic_direction::release;
        }
        if (yields.size() % types || yields.size() / types != products)
            throw std::invalid_argument("Invalid product yield dimensions");
        for (const auto& product : yields)
            if (product.source_column >= columns.size()) throw std::invalid_argument("Invalid product source");
        return true;
    }
};

template<template<class> class Buffer = device_buffer>
class metabolism_storage
{
    template<template<class> class> friend struct metabolism_binding;
    Buffer<michaelis_menten> kinetics;
    Buffer<product_release> yields;
    std::vector<metabolic_column> columns;

  public:
    constexpr const auto& layout() const noexcept { return columns; }
    const auto* demands() const { return kinetics.data(); }
    const auto* products() const { return yields.data(); }
};

template<template<class> class Buffer = device_buffer>
struct metabolism_binding
{
    using program_type = flux_program;
    using storage_type = metabolism_storage<Buffer>;
    using view_type = resident_metabolic_fluxes;

    template<class Columns>
    [[nodiscard]] static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if (!input.enabled()) return {};
        const auto width = checked_range(0, input.columns.size()).count;
        storage.columns = input.columns;
        (void)upload_table(storage.kinetics, input.kinetics);
        if (!input.yields.empty()) (void)upload_table(storage.yields, input.yields);
        return {columns.template allocate<real>(slots, false, width), width};
    }
};

using hypoxia_binding = column_binding<resident_hypoxia_memory>;

// A disabled type table must not allocate a dependent per-cell column.
template<class Program, class Storage>
[[nodiscard]] auto bind_metabolic_parameters(const Program& input, Storage& storage)
{
    return input.enabled() ? upload_table(storage.parameters, input.parameters) : nullptr;
}

struct atp_program
{
    const std::vector<resident_atp>& parameters;
    std::size_t types, width;
    bool enabled() const
    {
        if (parameters.empty()) return false;
        if (parameters.size() != types) throw std::invalid_argument("Invalid ATP type count");
        for (const auto& entry : parameters)
            if (entry.p_to_o2 > 0 && (entry.oxygen_column >= width || entry.lactate_column >= width))
                throw std::invalid_argument("Invalid ATP source column");
        return true;
    }
};

template<template<class> class Buffer = device_buffer>
struct atp_rates_storage
{
    Buffer<resident_atp> parameters;
};

template<template<class> class Buffer = device_buffer>
struct atp_rates_binding
{
    using program_type = atp_program;
    using storage_type = atp_rates_storage<Buffer>;
    using view_type = resident_atp_fluxes;
    template<class Columns>
    [[nodiscard]] static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        const auto* parameters = bind_metabolic_parameters(input, storage);
        return {parameters, parameters ? columns.template allocate<std::uint8_t>(slots) : nullptr};
    }
};

struct biosynthesis_program
{
    const std::vector<resident_biosynthesis_type>& types;
    const std::vector<resident_biosynthesis_term>& terms;
    std::size_t count, width;
    bool enabled() const
    {
        if (!tables_enabled(types, terms)) return false;
        if (types.size() != count) throw std::invalid_argument("Invalid biosynthesis type count");
        for (const auto& type : types)
            if (type.first > terms.size() || type.count > terms.size() - type.first)
                throw std::invalid_argument("Invalid biosynthesis term range");
        for (const auto& term : terms)
            if (term.flux_column >= width) throw std::invalid_argument("Invalid biosynthesis source column");
        return true;
    }
};

template<template<class> class Buffer = device_buffer>
struct biosynthesis_storage
{
    Buffer<resident_biosynthesis_type> types;
    Buffer<resident_biosynthesis_term> terms;
};

template<template<class> class Buffer = device_buffer>
struct biosynthesis_binding
{
    using program_type = biosynthesis_program;
    using storage_type = biosynthesis_storage<Buffer>;
    using view_type = resident_biosynthesis_view;
    template<class Columns>
    [[nodiscard]] static view_type bind(const program_type& input, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if (!input.enabled()) return {};
        return {upload_table(storage.types, input.types), upload_table(storage.terms, input.terms),
                columns.template allocate<real>(slots, false, resident_biosynthesis_columns)};
    }
};

struct oxidation_program
{
    const std::vector<resident_oxidation_type>& parameters;
    std::size_t types, width;
    unsigned int fields;
    bool enabled() const
    {
        if (parameters.empty()) return false;
        if (parameters.size() != types) throw std::invalid_argument("Invalid oxidation type count");
        for (const auto& p : parameters)
            if (p.active && (p.substrate >= fields || p.oxygen >= fields || p.product >= fields ||
                             p.consumption_column >= width || p.release_column >= width))
                throw std::invalid_argument("Invalid oxidation column");
        return true;
    }
};

template<template<class> class Buffer = device_buffer>
struct oxidation_storage
{
    Buffer<resident_oxidation_type> parameters;
};

template<template<class> class Buffer = device_buffer>
struct oxidation_binding
{
    using program_type = oxidation_program;
    using storage_type = oxidation_storage<Buffer>;
    using view_type = resident_oxidation_view;
    [[nodiscard]] static view_type bind(const program_type& input, storage_type& storage)
    {
        return {bind_metabolic_parameters(input, storage)};
    }
};

struct buffer_program
{
    const resident_buffer_parameters& input;
    unsigned int fields;
    bool enabled() const
    {
        if (!input.active) return false;
        if (input.component_count != input.components.size() || (input.component_count && input.acid_substrate >= fields))
            throw std::invalid_argument("Invalid buffer components");
        return input.component_count > 0;
    }
};

template<template<class> class Buffer = device_buffer>
struct buffer_storage
{
    Buffer<resident_buffer_component> components;
};

template<template<class> class Buffer = device_buffer>
struct buffer_binding
{
    using program_type = buffer_program;
    using storage_type = buffer_storage<Buffer>;
    using view_type = resident_buffer_readout;
    template<class Columns>
    [[nodiscard]] static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        if (!program.enabled()) return {};
        return {program.input, upload_table(storage.components, program.input.components),
                columns.template allocate<real>(slots)};
    }
};
}
