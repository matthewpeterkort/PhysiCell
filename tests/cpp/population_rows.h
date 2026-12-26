#pragma once

#include "simulation/population/storage/custom_data.h"
#include "simulation/population/storage/lineage.h"
#include "simulation/population/storage/rules.h"

#include <algorithm>
#include <memory>
#include <span>
#include <vector>

namespace
{
using namespace BioFVM;

template<class T>
struct HostBuffer
{
    std::vector<T> rows;
    void zero_bytes() { std::ranges::fill(rows, T{}); }
    void reserve(std::size_t count) { rows.resize(count); }
    std::size_t capacity() const { return rows.size(); }
    T* data() { return rows.data(); }

    const T* upload(std::span<const T> values)
    {
        rows.resize(values.size());
        std::ranges::copy(values, rows.begin());
        return rows.data();
    }

    void download(std::span<T> values) const
    {
        std::copy_n(rows.begin(), values.size(), values.begin());
    }
};

struct PopulationRows
{
    std::vector<std::shared_ptr<void>> columns;
    custom_data_storage<HostBuffer> custom;
    rule_program_storage<HostBuffer> instructions;
    rule_state_storage<HostBuffer> rules;
    lineage_event_storage<HostBuffer> events;

    template<class T> T* allocate(cell_slot slots, bool = false, unsigned width = 1)
    {
        auto rows = std::make_shared<std::vector<T>>(slots * width);
        columns.push_back(rows);
        return rows->data();
    }

    resident_custom_data bind_custom()
    {
        return custom_data_binding<HostBuffer>::bind({{12, 4, 100, 8}, {1, 0}}, custom, *this, 3);
    }

    resident_rule_state bind_rules()
    {
        resident_rule_program program;
        program.rate_width = 1;
        program.rates = {{0, 1, 1}, {{rule_target{resident_behavior::attack, 0}.key(), 0}}};
        program.contacts = {.by_type = {0, no_rule_column}, .live = 1, .width = 2};
        return rule_state_binding<HostBuffer>::bind({program, true}, rules, *this, 3);
    }

    resident_lineage bind_lineage()
    {
        return lineage_binding<HostBuffer>::bind({true, false}, events, *this, 3);
    }
};
}
