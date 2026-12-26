#pragma once

#include "simulation/population/phenotype/interactions/custom_data.h"

namespace BioFVM
{
template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
class custom_data_storage
{
    template<template<class> class> friend struct custom_data_binding;
    Buffer<real> defaults;
    Buffer<unsigned char> conserved;
};

template<template<class> class Buffer = device_buffer>
struct custom_data_binding
{
    using program_type = custom_data_program;
    using storage_type = custom_data_storage<Buffer>;
    using view_type = resident_custom_data;

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& storage, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (!program.enabled()) return view;
        view.stride = checked_range(0, program.conserved.size()).count;
        view.values = columns.template allocate<real>(slots, false, view.stride);
        view.defaults = upload_table(storage.defaults, program.defaults);
        view.conserved = upload_table(storage.conserved, program.conserved);
        return view;
    }
};
}
