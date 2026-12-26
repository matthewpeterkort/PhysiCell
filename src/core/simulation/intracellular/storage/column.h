#pragma once

#include "simulation/intracellular/state/column.h"

namespace BioFVM
{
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
