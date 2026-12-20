#pragma once

#include "simulation/cell.h"
#include "simulation/field/buffer_parameters.h"
#include "simulation/population.h"

#include <cstddef>

namespace BioFVM
{
struct resident_buffer_readout
{
    const resident_buffer_component* components = nullptr;
    unsigned int component_count = 0, acid_substrate = 0;
    real initial_ph = 0, water_p_kw = 0;
    real* ph = nullptr;

    PC_HOST_DEVICE bool enabled() const
    {
        return ph != nullptr && components != nullptr && component_count > 0;
    }

    PC_HOST_DEVICE real* data() const
    {
        return ph;
    }

    PC_HOST_DEVICE real read(cell_slot slot) const
    {
        return ph ? ph[slot] : real(0);
    }

    PC_HOST_DEVICE void reset(cell_slot slot) const
    {
        if (ph)
            ph[slot] = initial_ph;
    }

    PC_HOST_DEVICE void clear(cell_slot slot) const
    {
        if (ph)
            ph[slot] = 0;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        reset(slot);
    }

    PC_HOST_DEVICE void change_type(cell_slot slot) const
    {
        reset(slot);
    }

    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const
    {
        (void)parent;
        reset(daughter);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (ph)
            ph[to] = ph[from];
    }

    PC_HOST_DEVICE bool eligible(const resident_cell_attributes& cell, int voxel) const
    {
        return enabled() && cell.death < 0 && !cell.outside && cell.active && voxel >= 0;
    }

    PC_HOST_DEVICE inline real equilibrium(unsigned int voxel, const real* density, unsigned int voxels) const;

    PC_HOST_DEVICE bool assign(cell_slot slot, const resident_cell_attributes& cell, int voxel, real value) const
    {
        if (!ph)
            return false;
        if (!eligible(cell, voxel))
        {
            clear(slot);
            return false;
        }
        ph[slot] = value;
        return true;
    }

    PC_HOST_DEVICE inline void update(cell_slot slot, const resident_cell_attributes& cell, int voxel,
                                const real* density, unsigned int voxels) const;

    template<class Stream>
    void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (ph)
            stream.column(ph, static_cast<std::size_t>(rows));
    }
};
} // namespace BioFVM
