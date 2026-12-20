#pragma once

#include "simulation/population_records.h"
#include "simulation/population/storage/rate_writer.h"

namespace BioFVM::extensions
{
class PhenotypeCell;

struct NoPhenotype
{
    PC_HOST_DEVICE real operator()(const PhenotypeCell&) const { return 1; }
};

// A phenotype rule can read its own cell and local field and write rates
// declared at setup. The enclosing kernel owns the lifecycle transition.
class PhenotypeCell
{
    const resident_cell_attributes& cell;
    const real* scalars;
    real* const* rates;
    cell_slot slot;
    const real* field;
    unsigned int voxels;
    int voxel;

public:
    PC_HOST_DEVICE PhenotypeCell(const resident_cell_attributes& cell, cell_slot slot, const real* scalars,
                                 real* const* rates, const real* density, unsigned int count, int voxel)
        : cell(cell), scalars(scalars), rates(rates), slot(slot), field(density), voxels(count), voxel(voxel) {}

    PC_HOST_DEVICE resident_type_index type() const { return cell.type; }
    PC_HOST_DEVICE bool dead() const { return cell.death >= 0; }
    PC_HOST_DEVICE bool in_field() const { return voxel >= 0; }
    PC_HOST_DEVICE real concentration(unsigned int substrate) const
    {
        return field[static_cast<std::size_t>(substrate) * voxels + voxel];
    }
    PC_HOST_DEVICE real scalar(unsigned int column, real fallback) const
    {
        return scalars ? scalars[column] : fallback;
    }
    PC_HOST_DEVICE void set_secretion(unsigned int substrate, real value) const
    {
        write_resident_rate(rates, slot, substrate, value);
    }
    PC_HOST_DEVICE void set_death_rate(unsigned int model, real value) const
    {
        write_resident_rate(rates, slot, resident_max_substrates + model, value);
    }
};
}
