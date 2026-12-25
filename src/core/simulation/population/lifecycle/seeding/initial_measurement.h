#pragma once

#include "simulation/cell/types.h"

namespace BioFVM
{
// Sparse, row-ordered inputs. Indices are local to the declared cell type.
enum class measured_quantity : unsigned char { pool, progress, lesions, named_lesions, nucleotide, analog, phase, elapsed, plate_gap, plate_attached, plate_area, secretion,
                                               chromosomes, unattached, merotelic, plate_traction };

struct initial_measurement
{
    cell_slot row;
    measured_quantity quantity;
    unsigned int index;
    real value;
};
}
