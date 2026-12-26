#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/population/lifecycle/lineage/events.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace BioFVM
{
template<class T> class device_buffer;

struct lineage_program
{
    bool track, extrusion;
    bool enabled() const { return track; }
};

// One queue per population. Drain after event-producing phases, before checkpoint.
template<template<class> class Buffer = device_buffer>
class lineage_event_storage
{
    Buffer<lineage_event> events;
    Buffer<unsigned long long> count;

  public:
    using host_lifetime = population_queue;
    lineage_event_storage() = default;
    lineage_event_storage(const lineage_event_storage&) = delete;
    lineage_event_storage& operator=(const lineage_event_storage&) = delete;
    lineage_event_storage(lineage_event_storage&&) = default;
    lineage_event_storage& operator=(lineage_event_storage&&) = default;

    // Only the binder may replace buffers while constructing a new borrowed writer.
    class reservation
    {
        template<template<class> class> friend struct lineage_binding;
        reservation() {}
    };

    lineage_writer reserve(reservation, cell_slot slots, bool extrusion)
    {
        // Live phase changes and death onset can share a step with division and losses.
        const auto per_slot = 5u + unsigned(extrusion);
        if (slots > std::numeric_limits<std::size_t>::max() / (per_slot * sizeof(lineage_event)))
            throw std::length_error("Lineage event buffer size overflows");
        events.reserve(static_cast<std::size_t>(slots) * per_slot);
        count.reserve(1);
        count.zero_bytes();
        lineage_writer writer;
        writer.events = events.data();
        writer.count = count.data();
        writer.capacity = events.capacity();
        return writer;
    }

    std::vector<lineage_event> drain()
    {
        if (!count.capacity()) return {};
        std::array<unsigned long long, 1> size{};
        count.download(size);
        if (size[0] > events.capacity())
            throw std::runtime_error("Lineage event capacity exceeded");
        if (!size[0]) return {};
        std::vector<lineage_event> result(size[0]);
        events.download(result);
        count.zero_bytes();
        std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
            if (a.kind != b.kind) return a.kind < b.kind;
            return a.kind == lineage_event_kind::division ? a.daughter < b.daughter : a.cell < b.cell;
        });
        return result;
    }
};

template<template<class> class Buffer = device_buffer>
struct lineage_binding
{
    using program_type = lineage_program;
    using storage_type = lineage_event_storage<Buffer>;
    using view_type = resident_lineage;

    template<class Columns>
    static view_type bind(const program_type& program, storage_type& queue, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (!program.enabled()) return view;
        view.writer = queue.reserve({}, slots, program.extrusion);
        view.ancestry = columns.template allocate<lineage_entry>(slots);
        return view;
    }
};
}
