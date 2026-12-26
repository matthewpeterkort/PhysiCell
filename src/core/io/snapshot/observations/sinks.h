#pragma once

#include "io/snapshot/observations/context.h"

#include <utility>

namespace PhysiCell
{
struct Snapshot_Label
{
    std::string name, units;
    int index, size;
    bool shared_by_type;
};

// The optimized encoders write fixed groups of components. Check the actual
// observation order before publishing a compact matrix, even at equal width.
inline void validate_dense_layout(const Snapshot_Schema& schema, std::span<const Snapshot_Label> labels)
{
    if (!schema.projected || schema.format != Snapshot_Format::compact) return;
    const bool imported = schema.imported;
    const bool volume = schema.snapshot.projection.dense_volume;
    auto next = labels.begin();
    const auto expect = [&](std::string_view name, int width = 1) {
        while (next != labels.end() && next->shared_by_type) ++next;
        if (next == labels.end() || next->name != name || next->size != width)
            throw std::logic_error("Unexpected dense snapshot component, expected " + std::string(name));
        ++next;
    };
    expect("ID");
    expect("position", 3);
    if (volume) expect("total_volume");
    expect("cell_type");
    if (volume)
    {
        expect("nuclear_volume");
        expect("cytoplasmic_volume");
        expect("fluid_fraction");
    }
    expect("orientation", 3);
    if (!imported)
    {
        expect("pressure");
        expect("death_rates", BioFVM::resident_death_models);
    }
    expect("radius");
    if (volume)
    {
        expect("nuclear_radius");
        expect("surface_area");
    }
    if (!imported) expect("motility_vector", 3);
    for (; next != labels.end(); ++next)
        if (!next->shared_by_type) throw std::logic_error("Extra dense snapshot component");
}

struct Label_Buffer
{
    std::vector<Snapshot_Label>& labels;
    int& width;

    void operator()(std::string name, std::string units, int size, bool shared) const
    {
        if (size < 0 || size > std::numeric_limits<int>::max() - width)
            throw std::length_error("Invalid cell snapshot width");
        labels.push_back({std::move(name), std::move(units), width, size, shared});
        width += size;
    }
};

class Row_Buffer
{
    std::span<BioFVM::real> output;
    std::size_t& index;

  public:
    Row_Buffer(std::span<BioFVM::real> destination, std::size_t& cursor)
        : output(destination), index(cursor) {}

    void operator()(double datum) const
    {
        if (index >= output.size()) throw std::runtime_error("Cell snapshot column exceeds buffer");
        output[index++] = datum;
    }

};
}
