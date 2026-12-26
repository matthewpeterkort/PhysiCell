#pragma once

#include "io/snapshot/observations/context.h"

#include <algorithm>
#include <optional>

namespace PhysiCell
{
struct Snapshot_Label
{
    std::string name, units;
    int index, size;
    bool shared_by_type, registered;
};

// Legacy calls and registered descriptors append to the same frame layout.
struct Label_Buffer
{
    std::vector<Snapshot_Label>& labels;
    int& width;
    bool projected;

    void operator()(std::string name, std::string units, int size, std::optional<bool> shared = {},
                    bool registered = false) const
    {
        if (size < 0 || size > std::numeric_limits<int>::max() - width)
            throw std::length_error("Invalid cell snapshot width");
        labels.push_back({std::move(name), std::move(units), width, size, shared.value_or(projected), registered});
        width += size;
    }
};

class Row_Buffer
{
    std::span<BioFVM::real> output;
    std::span<const Snapshot_Label> labels;
    std::size_t& index;

  public:
    Row_Buffer(std::span<BioFVM::real> destination, std::span<const Snapshot_Label> layout, std::size_t& cursor)
        : output(destination), labels(layout), index(cursor) {}

    void operator()(double datum) const
    {
        if (index >= output.size()) throw std::runtime_error("Cell snapshot column exceeds buffer");
        output[index++] = datum;
    }

    // Transitional bulk operations can fill only a complete legacy label.
    template<class T> void legacy_array(const T* values, std::size_t count) const
    {
        if (!count) return;
        const auto label = std::upper_bound(labels.begin(), labels.end(), index,
            [](std::size_t start, const Snapshot_Label& item) {
                return start < static_cast<std::size_t>(item.index + item.size);
            });
        if (label == labels.end() || label->registered || std::size_t(label->index) != index ||
            std::size_t(label->size) != count || index > output.size() || count > output.size() - index)
            throw std::runtime_error("Invalid legacy snapshot array");
        std::copy_n(values, count, output.data() + index);
        index += count;
    }
};
}
