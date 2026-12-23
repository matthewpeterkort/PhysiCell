#pragma once

#include "simulation/intracellular/setup/inputs.h"

namespace PhysiCell::chemistry_setup
{
struct Bound_Turnover
{
    std::string protein;
    unsigned int amino{};
    unsigned int residues{};
    double recovered{};
    bool structural{};
};

struct Resolved_Protein
{
    const Protein_Production_Config* source{};
    unsigned int mature{}, product{}, immature = BioFVM::no_chemical_index;
    bool structural{};
    BioFVM::regulator_range regulators{}, turnover_regulators{};
    BioFVM::production_variation_parameters variation{};
};

struct Protein_Packing
{
    const Protein_Synthesis_Config* config{};
    std::map<std::string, Bound_Turnover> bound_turnover;
    std::vector<Resolved_Protein> proteins;
};

Protein_Packing prepare_protein_synthesis(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                          const Cell_Definition& definition, BioFVM::chemical_profile& profile);
void pack_gene_expression(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                          BioFVM::chemical_profile& profile);
std::vector<std::string> append_protein_reactions(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                                  Protein_Packing& proteins, BioFVM::chemical_profile& profile);
}
