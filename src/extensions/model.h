#pragma once

#include "io/input/yaml_config.h"
#include "extensions/plan.h"

namespace PhysiCell { class Cell_Definitions; }

namespace BioFVM
{
class Microenvironment;

namespace extensions
{
struct Inputs
{
    PhysiCell::Config_Node settings;
    const PhysiCell::Cell_Definitions& definitions;
    const Microenvironment& field;
};

Plan configure(const Inputs& inputs);
}
}
