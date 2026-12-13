#pragma once

#include "../population/columns.cuh"

namespace BioFVM::extensions
{
struct NoPhenotype {};

// A phenotype rule can read its own cell and local field and write rates
// declared at setup. The enclosing kernel owns the lifecycle transition.
class PhenotypeCell
{
    const resident_view& cells;
    cell_slot slot;
    const real* field;
    unsigned int voxels;
    int voxel;

public:
    __device__ PhenotypeCell(const resident_view& cells, cell_slot slot, const real* density,
                             unsigned int count, int voxel)
        : cells(cells), slot(slot), field(density), voxels(count), voxel(voxel) {}

    __device__ resident_type_index type() const { return cells.cells[slot].type; }
    __device__ bool dead() const { return cells.cells[slot].death >= 0; }
    __device__ bool in_field() const { return voxel >= 0; }
    __device__ real concentration(unsigned int substrate) const
    {
        return field[static_cast<std::size_t>(substrate) * voxels + voxel];
    }
    __device__ real scalar(unsigned int column, real fallback) const
    {
        return cells.custom_width
            ? cells.custom_values[static_cast<std::size_t>(slot) * cells.custom_width + column]
            : fallback;
    }
    __device__ void set_secretion(unsigned int substrate, real value) const
    {
        resident_set_rate(cells, slot, substrate, value);
    }
    __device__ void set_death_rate(unsigned int model, real value) const
    {
        resident_set_rate(cells, slot, resident_max_substrates + model, value);
    }
};
}
