#include "simulation/intracellular/setup/pack.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/constants.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace PhysiCell::chemistry_setup
{
using namespace BioFVM;

checkpoint_parameters pack_checkpoint(const Chemistry_Inputs& inputs, const Molecular_Checkpoint_Config& entry,
                                      const Population_Setup& initial, unsigned int type)
{
    const auto phase = inputs.phase(entry.phase);
    const auto& cycle = initial.phases[phase].cycle;
    if (cycle.divide || cycle.remove || cycle.end_link - cycle.first_link != 1 ||
        initial.links[cycle.first_link].destination != static_cast<int>(entry.next_phase))
        throw std::invalid_argument("Molecular checkpoint requires one non-dividing live transition to next_phase");
    if (const auto& replication = inputs.chemistry.replication)
    {
        const bool post = entry.phase == replication->exit_phase && entry.next_phase != replication->phase;
        if (!post && (replication->forks || entry.next_phase != replication->phase))
            throw std::invalid_argument("Molecular checkpoint conflicts with replication entry or exit");
    }
    const auto& packed = initial.types[type];
    if (entry.molecular)
    {
        const auto& growth = packed.growth;
        if (!entry.phase && (growth.nutrient.half || growth.crowding.half || growth.biomass.half))
            throw std::invalid_argument("Molecular entry overrides growth control. Use gated_clock");
        for (auto i = packed.first_rule; i < packed.last_rule; ++i)
        {
            const auto target = initial.rule_program.rules[i].target;
            if (target.behavior == resident_behavior::cycle_entry && target.index == entry.phase)
                throw std::invalid_argument("Molecular entry overrides a cycle rule. Use gated_clock");
        }
    }
    const auto found = inputs.indices.find(entry.activity);
    if (found == inputs.indices.end() || !inputs.chemistry.species[found->second.value].substrate.empty())
        throw std::invalid_argument("Checkpoint activity requires an internal species: " + entry.activity);
    const auto index = initial.chemistry.profiles[type].species_first + found->second.value;
    return {phase, cycle.first_link, initial.chemistry.species[index].column, real(entry.pause),
            real(entry.resume), real(entry.commit), entry.molecular, inputs.chemistry.species[found->second.value].compartment};
}
}
