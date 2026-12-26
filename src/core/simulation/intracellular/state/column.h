#pragma once

#include "simulation/contracts/slot_column.h"

namespace BioFVM
{
template<class Snapshot>
class optional_column : public slot_column<typename Snapshot::row_type>
{
    using Row = typename Snapshot::row_type;
    using Base = slot_column<Row>;

  public:
    using Base::at;
    using Base::enabled;
    PC_HOST_DEVICE constexpr Row& at(cell_slot slot) noexcept { return this->write(slot); }
    PC_HOST_DEVICE void seed(cell_slot slot) const { if (enabled()) this->write(slot) = {}; }

    template<class Archive> void check_format(Archive& archive) const
        requires requires { Snapshot::format; Snapshot::label; }
    {
        if (enabled()) archive.template expect<std::uint32_t>(Snapshot::format, Snapshot::label);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.column(this->data(), count);
    }

    template<class Download> void capture(Snapshot& snapshot, cell_slot count, Download download) const
    {
        snapshot.resize(enabled(), count);
        if (!snapshot.values.empty()) download(snapshot.values.data(), this->data(), count * sizeof(Row));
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

    PC_HOST_DEVICE constexpr bool enabled() const noexcept { return rows != nullptr; }
    PC_HOST_DEVICE constexpr unsigned columns() const noexcept { return width; }
    PC_HOST_DEVICE constexpr const T* row(cell_slot slot) const noexcept { return write_row(slot); }
    PC_HOST_DEVICE constexpr T* row(cell_slot slot) noexcept { return write_row(slot); }

  protected:
    PC_HOST_DEVICE constexpr T* write_row(cell_slot slot) const noexcept
    {
        return width ? rows + static_cast<std::size_t>(slot) * width : nullptr;
    }

  public:
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned i = 0; i < width; ++i) write_row(to)[i] = row(from)[i];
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
