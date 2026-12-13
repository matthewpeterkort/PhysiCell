#pragma once

#include <vector>

#include "resident_population.h"
#include "cell_model/phenotype.h"
#include "cell_model/custom.h"

namespace PhysiCell
{

struct Resident_Model_Packing
{
    std::vector<Phenotype> seed_defaults;
    bool store_custom = false;
};

Resident_Model_Packing pack_resident_model(Microenvironment& microenvironment,
    const Cell_Definitions& definitions, const Signal_Behavior& signals,
    unsigned int substrates, resident_population& initial);

gpu_phenotype_input pack_phenotype_input(const Phenotype& phenotype);
std::vector<BioFVM::real> pack_custom_cell_data(const Custom_Cell_Data& custom);

}
