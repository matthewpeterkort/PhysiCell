#pragma once

#include "simulation/population/storage/columns.h"

namespace BioFVM::extensions
{
class PhenotypeCell;

struct NoPhenotype
{
    KOKKOS_FUNCTION real operator()(const PhenotypeCell&) const { return 1; }
};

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
    KOKKOS_FUNCTION PhenotypeCell(const resident_view& cells, cell_slot slot, const real* density,
                             unsigned int count, int voxel)
        : cells(cells), slot(slot), field(density), voxels(count), voxel(voxel) {}

    KOKKOS_FUNCTION resident_type_index type() const { return cells.cells[slot].type; }
    KOKKOS_FUNCTION bool dead() const { return cells.cells[slot].death >= 0; }
    KOKKOS_FUNCTION bool in_field() const { return voxel >= 0; }
    KOKKOS_FUNCTION real concentration(unsigned int substrate) const
    {
        return field[static_cast<std::size_t>(substrate) * voxels + voxel];
    }
    KOKKOS_FUNCTION real scalar(unsigned int column, real fallback) const
    {
        return cells.custom_width
            ? cells.custom_values[static_cast<std::size_t>(slot) * cells.custom_width + column]
            : fallback;
    }
    KOKKOS_FUNCTION void set_secretion(unsigned int substrate, real value) const
    {
        resident_set_rate(cells, slot, substrate, value);
    }
    KOKKOS_FUNCTION void set_death_rate(unsigned int model, real value) const
    {
        resident_set_rate(cells, slot, resident_max_substrates + model, value);
    }
};
}
