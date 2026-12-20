#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace PhysiCell
{
using Chemical_Terms = std::vector<std::pair<std::string, double>>;

struct Intracellular_Species
{
    std::string name, substrate;
    double initial_amount = 0;
    Chemical_Terms inventory;
};

struct Intracellular_Reaction
{
    std::string name, law, driver, inhibitor;
    Chemical_Terms reactants, products;
    double rate = 0, half = 0, inhibition_half = 0;
    bool external = false;
};

struct Replication_Config
{
    unsigned int phase = 0, exit_phase = 0;
    std::string nucleotide, analog;
    double target = 0, rate = 0, analog_weight = 0;
    double stress_per_fmol = 0, shortage_stress_per_fmol = 0, repair_rate = 0;
    double arrest_threshold = 0, recovery_threshold = 0, death_rate_per_stress = 0;
    double initial_progress = 0, initial_stress = 0;
};

struct Intracellular_Chemistry
{
    std::vector<Intracellular_Species> species;
    std::vector<Intracellular_Reaction> reactions;
    std::optional<Replication_Config> replication;
    unsigned int substeps = 1;
    bool record_fluxes = false;
};
}
