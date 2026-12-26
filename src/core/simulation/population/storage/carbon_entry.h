#pragma once

#include "simulation/cell/metabolism/carbon_entry_program.h"
#include "simulation/contracts/binding.h"
#include "simulation/population/phenotype/metabolism/carbon_entry.h"

namespace BioFVM
{
template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
struct carbon_entry_storage
{
    Buffer<resident_carbon_entry_type> types;
    Buffer<resident_carbon_entry_reaction> reactions;
    Buffer<resident_carbon_entry_term> terms;
};

template<template<class> class Buffer = device_buffer>
struct carbon_entry_binding
{
    using program_type = carbon_entry_program;
    using storage_type = carbon_entry_storage<Buffer>;
    using view_type = resident_carbon_entry_view;

    [[nodiscard]] static view_type bind(const program_type& program, storage_type& storage)
    {
        // Decompose the entire program so a new table breaks this binding at compile time.
        const auto& [types, reactions, terms] = program;
        if (!program.enabled())
            return {};
        return {upload_table(storage.types, types),
                upload_table(storage.reactions, reactions),
                upload_table(storage.terms, terms)};
    }
};
} // namespace BioFVM
