#pragma once

#include "simulation/population_setup.h"
#include <vector>

#include "resident_population.h"
#include "cell_model/phenotype.h"

namespace PhysiCell
{

struct Resident_Model_Packing
{
    std::vector<Phenotype> seed_defaults;
    bool store_custom = false;
};

Resident_Model_Packing pack_resident_model(BioFVM::Microenvironment& microenvironment,
    const Cell_Definitions& definitions, const Signal_Behavior& signals,
    unsigned int substrates, BioFVM::Population_Setup& initial);

BioFVM::gpu_phenotype_input pack_phenotype_input(const Phenotype& phenotype);

}
