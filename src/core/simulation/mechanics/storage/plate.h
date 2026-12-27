#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/mechanics/state/fiber_turnover.h"
#include "simulation/mechanics/state/plate.h"

namespace BioFVM
{
struct plate_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_plate_attachment;

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        auto view = column_binding<view_type>::bind(needs.attachment, columns, slots);
        view.configure(needs.vertical);
        return view;
    }
};

struct extrusion_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_extrusion;

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        return column_binding<view_type>::bind(needs.extrusion, columns, slots);
    }
};

struct fiber_turnover_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_fiber_turnover;

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        return column_binding<view_type>::bind(needs.turnover, columns, slots);
    }
};

struct footprints_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_footprints;

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        return column_binding<view_type>::bind(needs.spreading, columns, slots);
    }
};

}
