#pragma once

#include "simulation/cell/types.h"
#include "simulation/contracts/binding.h"

namespace BioFVM
{
// One optional record per slot. Relocation preserves it. Division belongs to the owner.
template<class Snapshot>
class optional_column
{
    template<class> friend struct column_binding;
    using Row = typename Snapshot::row_type;
    static_assert(DeviceRecord<Row>);
    Row* rows{};

  public:
    using element_type = Row;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE Row& at(cell_slot slot) const { return rows[slot]; }
    PC_HOST_DEVICE void seed(cell_slot slot) const { if (enabled()) at(slot) = {}; }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (enabled()) at(to) = at(from); }

    template<class Archive> void check_format(Archive& archive) const
        requires requires { Snapshot::format; Snapshot::label; }
    {
        if (enabled()) archive.template expect<std::uint32_t>(Snapshot::format, Snapshot::label);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.column(rows, count);
    }

    template<class Download> void capture(Snapshot& snapshot, cell_slot count, Download download) const
    {
        snapshot.resize(enabled(), count);
        if (!snapshot.values.empty()) download(snapshot.values.data(), rows, count * sizeof(Row));
    }
};

// Runtime-width rows use a separate representation so single columns never
// carry a stride. The host binder checks the width before allocation.
template<DeviceRecord T, class Snapshot>
class column_matrix
{
    template<class, class> friend struct named_columns_binding;
    friend struct production_variation_binding;
    T* rows{};
    unsigned width{};

  public:
    using element_type = T;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE unsigned columns() const { return width; }
    PC_HOST_DEVICE T* row(cell_slot slot) const
    {
        return width ? rows + static_cast<std::size_t>(slot) * width : nullptr;
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned i = 0; i < width; ++i) row(to)[i] = row(from)[i];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.column(rows, static_cast<std::size_t>(count) * width);
    }

    template<class Download> void capture(Snapshot& snapshot, cell_slot count, Download download) const
    {
        auto& values = snapshot.values;
        values.resize(enabled() ? static_cast<std::size_t>(count) * width : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(T));
    }
};
}
