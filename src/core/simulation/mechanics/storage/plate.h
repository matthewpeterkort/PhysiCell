#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/mechanics/state/plate.h"

namespace BioFVM
{
struct plate_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_plate_attachment;
    static_assert(DeviceRecord<plate_attachment>);

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (needs.attachment) view.poses = columns.template allocate<plate_attachment>(slots);
        view.vertical = needs.vertical;
        return view;
    }
};

struct extrusion_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_extrusion;
    static_assert(DeviceRecord<live_extrusion>);

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (needs.extrusion) view.strokes = columns.template allocate<live_extrusion>(slots);
        return view;
    }
};

struct footprints_binding
{
    using requirements_type = plate_requirements;
    using view_type = resident_footprints;
    static_assert(DeviceRecord<cell_footprint>);

    template<class Columns>
    static view_type bind(const requirements_type& needs, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (needs.spreading) view.disks = columns.template allocate<cell_footprint>(slots);
        return view;
    }
};

}
