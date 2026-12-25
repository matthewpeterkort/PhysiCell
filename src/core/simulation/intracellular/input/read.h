#pragma once

#include "simulation/intracellular/model/network.h"

#include <string>

#include "io/input/model_fields.h"

namespace physicell_api {
struct DNADamageT;
struct IntrinsicApoptosisT;
struct LesionClassT;
struct MitosisT;
struct MolecularCheckpointT;
struct NumberEntryT;
struct ProteinSynthesisT;
struct ReactionRegulatorT;
struct ReplicationForksT;
struct ReplicationT;
}

namespace PhysiCell::chemistry_input
{
double number(std::optional<double> node, const char* key, double default_value = 0);
unsigned int integer(std::optional<std::int64_t> node, const char* key, unsigned int fallback, unsigned int maximum);
std::string name(const std::string& node, const char* key);
Chemical_Terms terms(const Model_List<physicell_api::NumberEntryT>& node);
double required_rate(std::optional<double> node, const char* key);
Reaction_Regulators read_regulators(const Model_List<physicell_api::ReactionRegulatorT>& node, bool capacity = false);
DNA_Damage_Config read_damage(const physicell_api::DNADamageT& node);
DNA_Damage_Config read_damage(const physicell_api::LesionClassT& node);
Molecular_Checkpoint_Config read_checkpoint(const physicell_api::MolecularCheckpointT& node);
Mitotic_Progression_Config read_mitosis(const physicell_api::MitosisT& item);
void read_response(const physicell_api::ReplicationForksT& node, Replication_Forks_Config& result);
Replication_Forks_Config read_forks(const physicell_api::ReplicationForksT& node);
Intrinsic_Apoptosis_Config read_apoptosis(const physicell_api::IntrinsicApoptosisT& node);
Replication_Config read_replication(const physicell_api::ReplicationT& node);
Protein_Synthesis_Config read_protein_synthesis(const physicell_api::ProteinSynthesisT& node);
}
