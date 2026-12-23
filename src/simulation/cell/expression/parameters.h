#pragma once

#include "simulation/intracellular/device/index.h"
#include "simulation/intracellular/device/regulation.h"
#include "simulation/primitives/allocation/policy.h"

namespace BioFVM
{
enum class production_action : unsigned char { none, synthesis, turnover, maturation, bound_turnover, transcription, transcript_decay };

struct protein_synthesis_program
{
    unsigned int energy = no_chemical_index, spent = no_chemical_index;
    unsigned int amino = no_chemical_index;
    real reference_volume{}, capacity{}, maintenance{}, max_recharges{}, memory_min{};
    real solid_yield{}, nuclear_fraction{};
    regulator_range capacity_regulators{};
    bool solid_basis{};
    bool counted{};

    PC_HOST_DEVICE bool enabled() const { return energy != no_chemical_index; }
    PC_HOST_DEVICE primitives::AllocationPolicy policy() const
    {
        return enabled() || counted ? primitives::AllocationPolicy::redistribute : primitives::AllocationPolicy::proportional;
    }
    PC_HOST_DEVICE bool coupled() const { return max_recharges > 0; }
    PC_HOST_DEVICE bool translates() const { return amino != no_chemical_index; }
};

enum class production_initial_state : unsigned char { on, off, stationary };
enum class production_daughter_state : unsigned char { inherit, stationary };

struct production_variation_parameters
{
    std::uint64_t target_key{}, capacity_key{};
    real on_rate{}, off_rate{}, log_sigma{}, rho{};
    unsigned int column = no_chemical_index;
    production_initial_state initial = production_initial_state::off;
    production_daughter_state daughter = production_daughter_state::inherit;
    bool activity{}, capacity{};
};

struct chromatin_parameters
{
    unsigned int column{};
    real reversible{}, persistent{}, write{}, lock{}, reopen{}, erase{};
    real accessible_output{}, reversible_output{}, persistent_output{}, maintenance{};
    regulator_range writer{}, eraser{};
};
}
