#pragma once

#include "simulation/intracellular/model/network.h"
#include "simulation/intracellular/device/profile.h"

#include <map>
#include <stdexcept>
#include <string_view>

namespace BioFVM
{
class Microenvironment;
struct chemistry_program;
}

namespace PhysiCell
{
class Cell_Definition;
struct ATP_Coupling_Config;

namespace chemistry_setup
{
using Species_Indices = std::map<std::string, BioFVM::primitives::SpeciesId>;

struct Chemistry_Inputs
{
    const BioFVM::Microenvironment& field;
    const Intracellular_Chemistry& chemistry;
    const Species_Indices& indices;
    const ATP_Coupling_Config* coupling;
    unsigned int live_phase;
    std::size_t phase_count;
    bool has_traction;

    unsigned int phase(unsigned int index) const;
    unsigned int internal(const std::string& name) const;
    BioFVM::chemical_regulator resolve(const Reaction_Regulator& source) const;
    BioFVM::regulator_range pack(BioFVM::chemistry_program& program, const Reaction_Regulators& regulators) const;
};

inline unsigned int checked_index(std::size_t value, std::string_view what)
{
    if (value >= BioFVM::no_chemical_index)
        throw std::invalid_argument(std::string(what) + " exceeds the supported unsigned index range");
    return static_cast<unsigned int>(value);
}

struct Reaction_Builder;
std::vector<std::string> pack_cell_reactions(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                              const Cell_Definition& definition, BioFVM::chemical_profile& profile);
}
}
