#pragma once

#include "simulation/limits.h"

#include <array>
#include <memory>
#include <vector>

namespace BioFVM::extensions
{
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
}
