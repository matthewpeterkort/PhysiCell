#pragma once

#include "simulation/cell.h"
#include "simulation/cell/metabolism.h"
#include "simulation/population.h"
#include "simulation/population/voxel_runs.h"
#include "simulation/population/storage/control.h"
#include "diagnostics.h"
#include <cstdint>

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

    PC_HOST_DEVICE real equilibrium(unsigned int voxel, const real* density, unsigned int voxels) const
    {
        const auto acid = density[static_cast<std::size_t>(acid_substrate) * voxels + voxel];
        return buffer_equilibrium_ph(acid > real(0) ? acid : real(0), initial_ph, water_p_kw,
                                     components, component_count);
    }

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

    PC_HOST_DEVICE void update(cell_slot slot, const resident_cell_attributes& cell, int voxel,
                                const real* density, unsigned int voxels) const
    {
        if (!ph)
            return;
        if (!eligible(cell, voxel))
        {
            clear(slot);
            return;
        }
        ph[slot] = equilibrium(static_cast<unsigned int>(voxel), density, voxels);
    }

    template<class Stream>
    void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (ph)
            stream.column(ph, static_cast<std::size_t>(rows));
    }
};

template<bool sorted_keys, class Cell>
struct buffer_shared_update
{
    resident_buffer_readout buffer;
    const Cell* cells;
    const resident_control* control;
    const cell_slot* ranges;
    const cell_slot* slots;
    const real* density;
    unsigned int voxels;
    buffer_shared_diagnostics* diagnostics;

    PC_HOST_DEVICE void assign_run(const exchange_voxel<sorted_keys>& bin, cell_slot count) const
    {
        const auto value = buffer.equilibrium(bin.voxel, density, voxels);
        unsigned long long assigned = 0, cleared = 0;
        for (auto i = bin.first; i < count && bin.contains(i, ranges); ++i)
        {
            const auto slot = slots[i];
            if (slot >= count)
                continue;
            if (buffer.assign(slot, cells[slot], static_cast<int>(bin.voxel), value))
                ++assigned;
            else
                ++cleared;
        }
        if (diagnostics)
        {
            Kokkos::atomic_add(&diagnostics->voxel_solves, 1ULL);
            Kokkos::atomic_add(&diagnostics->cells, assigned);
            Kokkos::atomic_add(&diagnostics->cleared, cleared);
        }
    }

    PC_HOST_DEVICE void clear_tail(cell_slot first, cell_slot count) const
    {
        unsigned long long cleared = 0;
        for (auto i = first; i < count; ++i)
        {
            const auto slot = slots[i];
            if (slot < count)
            {
                buffer.clear(slot);
                ++cleared;
            }
        }
        if (diagnostics && cleared)
            Kokkos::atomic_add(&diagnostics->cleared, cleared);
    }

    PC_HOST_DEVICE void operator()(std::uint64_t row) const
    {
        const auto count = control->count;
        if constexpr (!sorted_keys)
        {
            if (row > voxels)
                return;
            if (row == voxels)
            {
                clear_tail(ranges[voxels], count);
                return;
            }
            const auto bin = exchange_voxel<false>::locate(row, ranges, count, voxels);
            if (bin.first == bin.limit || bin.first >= count)
                return;
            assign_run(bin, count);
        }
        else
        {
            if (row >= count)
                return;
            const auto key = static_cast<unsigned int>(ranges[row]);
            if (key >= voxels)
            {
                if (row == 0 || ranges[row - 1] != key)
                {
                    cell_slot end = static_cast<cell_slot>(row);
                    while (end < count && ranges[end] == key)
                        ++end;
                    clear_tail(static_cast<cell_slot>(row), end);
                }
                return;
            }
            const auto bin = exchange_voxel<true>::locate(row, ranges, count, voxels);
            if (bin.first == bin.limit || bin.first >= count)
                return;
            assign_run(bin, count);
        }
    }
};
} // namespace BioFVM
