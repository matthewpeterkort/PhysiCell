#pragma once

#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/atp_rates.h"
#include "simulation/population/api.h"
#include "simulation/metabolic_columns.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
// Six ATP outputs are a pure projection of the realized metabolic flux row and
// the type's typed accounting parameters. Retain only a narrow validity marker
// per cell; the flux row and parameters are already owned by their existing
// features and follow the same lifecycle.
struct atp_fluxes
{
    const resident_atp* parameters = nullptr;
    std::uint8_t* valid = nullptr;

    PC_HOST_DEVICE bool enabled() const
    {
        return parameters != nullptr && valid != nullptr;
    }

    PC_HOST_DEVICE bool isValid(cell_slot slot) const
    {
        return enabled() && valid[slot] != 0;
    }

    PC_HOST_DEVICE atp_flux_values values(cell_slot slot, unsigned int type, metabolic_flux_row fluxes) const
    {
        if (!isValid(slot))
            return {0, 0, 0, 0, 0, 0};
        const auto& accounting = parameters[type];
        if (!(accounting.p_to_o2 > real(0)))
            return {0, 0, 0, 0, 0, 0};
        return atp_production_rates(accounting,
            fluxes[accounting.oxygen_column], fluxes[accounting.lactate_column]);
    }

    PC_HOST_DEVICE real read(cell_slot slot, unsigned int column, unsigned int type,
                             metabolic_flux_row fluxes) const
    {
        const auto result = values(slot, type, fluxes);
        switch (column)
        {
        case 0: return result.oxidative;
        case 1: return result.glycolytic;
        case 2: return result.total;
        case 3: return result.linked;
        case 4: return result.leak;
        case 5: return result.unassigned;
        default: return 0;
        }
    }

    PC_HOST_DEVICE void materialize(cell_slot slot, unsigned int type, metabolic_flux_row fluxes,
                                    real* output) const
    {
        const auto result = values(slot, type, fluxes);
        output[0] = result.oxidative;
        output[1] = result.glycolytic;
        output[2] = result.total;
        output[3] = result.linked;
        output[4] = result.leak;
        output[5] = result.unassigned;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        clear(slot);
    }

    PC_HOST_DEVICE void change_type(cell_slot slot) const
    {
        clear(slot);
    }

    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const
    {
        (void)parent;
        clear(daughter);
    }

    PC_HOST_DEVICE void clear(cell_slot slot) const
    {
        if (valid)
            valid[slot] = 0;
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (valid)
            valid[to] = valid[from];
    }

    PC_HOST_DEVICE void update(cell_slot slot, const resident_cell_attributes& cell,
                                metabolic_flux_row fluxes) const
    {
        (void)fluxes;
        if (!valid)
            return;
        const auto& accounting = parameters[cell.type];
        valid[slot] = (cell.death < 0 && !cell.outside && cell.active && accounting.p_to_o2 > real(0)) ? 1 : 0;
    }
};
}
