#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/intracellular/state/protein_synthesis.h"

namespace BioFVM
{
struct protein_synthesis_binding
{
    using requirements_type = protein_synthesis_requirements;
    using view_type = resident_protein_synthesis;
    static_assert(DeviceRecord<protein_growth_state> && DeviceRecord<maintenance_history>);

    template<class Columns>
    [[nodiscard]] static view_type bind(const requirements_type& required, Columns& columns, cell_slot slots)
    {
        view_type view;
        if (required.growth) view.growth = columns.template allocate<protein_growth_state>(slots);
        if (required.maintenance) view.maintenance = columns.template allocate<maintenance_history>(slots);
        return view;
    }
};
}
