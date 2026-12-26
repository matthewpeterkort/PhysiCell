#pragma once

#include "simulation/intracellular/records/index.h"

namespace BioFVM
{
struct apoptosis_parameters
{
    unsigned int pore = no_chemical_index, mitochondrial_c{}, cytosolic_c{}, apaf{}, loaded_apaf{};
    unsigned int pro9{}, active9{}, pro3{}, active3{}, death_model = no_chemical_index;
    real mitochondrial_fraction{}, cytosolic_fraction{}, conductance{}, assembly{}, activate9{}, activate3{};
    real subunits{}, sites{}, cleavage{};
    bool whole_pores{};
    unsigned int released9 = no_chemical_index;
    real release_per_min{};

    PC_HOST_DEVICE bool enabled() const { return pore != no_chemical_index; }
};
}
