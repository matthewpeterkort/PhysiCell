#pragma once

#include "simulation/intracellular/model/network.h"
#include "io/input/yaml_config.h"

#include <initializer_list>
#include <span>
#include <string_view>

namespace PhysiCell::chemistry_input
{
void keys(Config_Node node, std::span<const std::string_view> allowed);
inline void keys(Config_Node node, std::initializer_list<std::string_view> allowed)
{
    keys(node, std::span(allowed.begin(), allowed.size()));
}
double number(Config_Node node, const char* key, double default_value = 0);
unsigned int integer(Config_Node node, const char* key, unsigned int fallback, unsigned int maximum);
std::string name(Config_Node node, const char* key);
Chemical_Terms terms(Config_Node node);
double required_rate(Config_Node node, const char* key);
Reaction_Regulators read_regulators(Config_Node node, bool capacity = false);
DNA_Damage_Config read_damage(Config_Node node, bool named = false);
Molecular_Checkpoint_Config read_checkpoint(Config_Node node);
Mitotic_Progression_Config read_mitosis(Config_Node item);
void read_response(Config_Node node, Replication_Forks_Config& result);
Replication_Forks_Config read_forks(Config_Node node);
Intrinsic_Apoptosis_Config read_apoptosis(Config_Node node);
Replication_Config read_replication(Config_Node node);
Protein_Synthesis_Config read_protein_synthesis(Config_Node node);
}
