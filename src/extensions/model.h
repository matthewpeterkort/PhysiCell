#pragma once

#include "config/yaml_config.h"

#include <array>
#include <memory>
#include <vector>

namespace PhysiCell { class Cell_Definitions; }

namespace BioFVM
{
class Microenvironment;

inline constexpr unsigned int resident_max_substrates = 8;
inline constexpr unsigned int resident_death_models = 2;

namespace extensions
{
struct Inputs
{
    PhysiCell::Config_Node settings;
    const PhysiCell::Cell_Definitions& definitions;
    const Microenvironment& field;
};

// A model declares writes before the engine chooses the population layout.
struct Requirements
{
    std::array<bool, resident_max_substrates> secretion{};
    std::array<bool, resident_death_models> death_rates{}, can_die{};
    std::vector<unsigned int> deferred_motility;
    unsigned int spring_degree = 0;
    bool nuclear_target = false;

    void write_secretion(unsigned int substrate);
    void write_death_rate(unsigned int model);
    void own_contacts(unsigned int default_degree);
};

struct Configuration;
struct Plan
{
    std::shared_ptr<const Configuration> configuration;
    Requirements needs;
};

Plan configure(const Inputs& inputs);
}
}
