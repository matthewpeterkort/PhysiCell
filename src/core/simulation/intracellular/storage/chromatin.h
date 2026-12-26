#pragma once

#include "simulation/intracellular/chromatin_program.h"
#include "simulation/intracellular/state/chromatin.h"

namespace BioFVM
{
template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
struct chromatin_storage
{
    Buffer<chromatin_parameters> loci;
    std::vector<std::string> names;
};

template<template<class> class Buffer = device_buffer>
struct chromatin_binding
{
    using program_type = chromatin_program;
    using storage_type = chromatin_storage<Buffer>;
    using view_type = resident_chromatin;

    template<class Columns>
    [[nodiscard]] static view_type bind(const program_type& program, storage_type& storage,
                                        Columns& columns, cell_slot slots)
    {
        const auto& [loci, names] = program;
        const auto width = program.width();
        storage.names = names;
        view_type view;
        if (width)
            view.allocate(columns, slots, upload_table(storage.loci, loci), width);
        return view;
    }
};
}
