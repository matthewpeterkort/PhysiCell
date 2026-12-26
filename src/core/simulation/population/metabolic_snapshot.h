#pragma once

#include "simulation/metabolic_columns.h"
#include "simulation/population_records.h"

#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct internalized_snapshot
{
    std::vector<real> amounts;
};

struct secretion_snapshot
{
    std::vector<std::vector<real>> columns;
};

struct substrate_snapshot
{
    std::shared_ptr<const std::vector<resident_substrate>> profiles;
    std::vector<unsigned int> indices;

    const resident_substrate* exchange(std::size_t row, std::size_t width) const
    {
        const auto index = indices.empty() ? 0 : indices.at(row);
        if (!index) return nullptr;
        if (!profiles || !width || index > profiles->size() / width)
            throw std::logic_error("Missing substrate profile");
        return profiles->data() + (index - 1) * width;
    }
};

struct membrane_snapshot
{
    std::vector<real> amounts, release, transfer;

    template<class Layout> void configure(const Layout& layout)
    {
        release.resize(layout.size());
        transfer.resize(layout.size());
        for (std::size_t i = 0; i < layout.size(); ++i)
        {
            release[i] = layout[i].release;
            transfer[i] = layout[i].transfer;
        }
    }

    bool configured(std::size_t width, std::size_t rows, std::span<const metabolic_column> columns) const
    {
        if (release.empty()) return false;
        if (!width || release.size() % width || transfer.size() != release.size() ||
            amounts.size() % width || amounts.size() / width != rows)
            throw std::logic_error("Invalid intracellular substrate layout");
        for (const auto& column : columns)
            if (column.substrate >= width)
                throw std::logic_error("Invalid membrane substrate index");
        return true;
    }
};

struct metabolism_snapshot
{
    std::vector<metabolic_column> columns;
    std::vector<real> values;
};

struct metabolic_readout
{
    bool enabled{};
    std::vector<real> values;

    template<class Download>
    void capture(const real* source, std::size_t count, Download download)
    {
        enabled = source != nullptr;
        values.resize(enabled ? count : 0);
        if (!values.empty()) download(values.data(), source, values.size() * sizeof(real));
    }
};

struct atp_snapshot : metabolic_readout {};
struct biosynthesis_snapshot : metabolic_readout {};
struct buffer_snapshot : metabolic_readout {};
struct hypoxia_snapshot : metabolic_readout {};
}
