#pragma once

#include "simulation/cell/types.h"
#include "simulation/contracts/binding.h"

namespace BioFVM
{
// Device lambdas capture borrowed handles by value. Only owner operations
// may write through a const handle.
struct no_column_metadata {};

template<DeviceRecord T, DeviceRecord Metadata = no_column_metadata>
class slot_column
{
    template<class> friend struct column_binding;
    T* rows{};
    // Deliberately no [[no_unique_address]] here: this nvcc/Kokkos build
    // zeroes the whole containing struct when a member with an empty
    // [[no_unique_address]] subobject is passed by value (kernel capture
    // and scalar deep_copy). The one-byte metadata slot is harmless.
    Metadata metadata{};

  protected:
    constexpr void configure(Metadata settings) noexcept { metadata = settings; }
    constexpr const Metadata& configuration() const noexcept { return metadata; }
    PC_HOST_DEVICE constexpr T& write(cell_slot slot) const noexcept { return rows[slot]; }
    PC_HOST_DEVICE constexpr T* data() const noexcept { return rows; }

  public:
    using element_type = T;

    PC_HOST_DEVICE constexpr bool enabled() const noexcept { return rows != nullptr; }
    PC_HOST_DEVICE constexpr const T& at(cell_slot slot) const noexcept { return rows[slot]; }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (enabled()) write(to) = at(from);
    }
};

template<class View>
struct column_binding
{
    using requirements_type = bool;
    using view_type = View;

    template<class Columns>
    [[nodiscard]] static View bind(const bool& required, Columns& columns, cell_slot slots)
    {
        View view;
        if (required) view.rows = columns.template allocate<typename View::element_type>(slots);
        return view;
    }
};
}
