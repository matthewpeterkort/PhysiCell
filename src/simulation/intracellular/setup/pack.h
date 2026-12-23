#pragma once

#include "simulation/intracellular/setup/inputs.h"
#include "simulation/population/setup_data.h"

namespace PhysiCell::chemistry_setup
{
BioFVM::dna_damage_parameters pack_damage(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                   const DNA_Damage_Config& damage);
void pack_lesions(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs, BioFVM::chemical_profile& profile, const std::string& type);
BioFVM::checkpoint_parameters pack_checkpoint(const Chemistry_Inputs& inputs, const Molecular_Checkpoint_Config& entry,
                                      const BioFVM::Population_Setup& initial, unsigned int type);
BioFVM::fork_parameters pack_forks(const Chemistry_Inputs& inputs, const Replication_Forks_Config& f,
                           const BioFVM::Population_Setup& initial, unsigned int type);
void pack_fork_recovery(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs, BioFVM::chemical_profile& profile);
void pack_response(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs, BioFVM::chemical_profile& profile);
void pack_nucleotides(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs, BioFVM::chemical_profile& profile);
void pack_pore_assembly(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs, BioFVM::chemical_profile& profile);
BioFVM::apoptosis_parameters pack_apoptosis(const Chemistry_Inputs& inputs, const Intrinsic_Apoptosis_Config& a,
                                     const BioFVM::Population_Setup& initial, unsigned int type, Cell_Definition& definition);
void pack_chromatin(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs, BioFVM::chemical_profile& profile);
BioFVM::mitosis_parameters pack_mitosis(BioFVM::chemistry_program& program, const Chemistry_Inputs& inputs,
                                    const BioFVM::Population_Setup& initial, const BioFVM::chemical_profile& profile);
BioFVM::replication_parameters pack_replication(const Replication_Config& source, Cell_Definition& definition,
                                         const BioFVM::Population_Setup& initial, unsigned int type,
                                         const Species_Indices& indices);
}
