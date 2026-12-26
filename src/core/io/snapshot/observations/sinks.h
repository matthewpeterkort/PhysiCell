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
