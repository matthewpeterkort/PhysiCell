#pragma once

#include "simulation/cell/model/phenotype.h"

#include <vector>

namespace BioFVM
{
class Microenvironment;
struct Population_Setup;
struct gpu_phenotype_input;
}

namespace PhysiCell
{
class Cell_Definitions;
class Signal_Behavior;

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
