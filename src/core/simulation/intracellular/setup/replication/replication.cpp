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

replication_parameters pack_replication(const Replication_Config& source, Cell_Definition& definition,
                                         const Population_Setup& initial, unsigned int type,
                                         const Species_Indices& indices)
{
    const auto& cycle = definition.phenotype.cycle.model();
    if (source.phase >= cycle.phases.size() || source.exit_phase >= cycle.phases.size() ||
        source.phase == source.exit_phase)
        throw std::invalid_argument("Invalid replication phase in " + definition.name);
    if (source.initial_progress > 0 && definition.phenotype.cycle.data.current_phase_index != static_cast<int>(source.phase))
        throw std::invalid_argument("Initial replication progress requires seeding in the replication phase in " + definition.name);
    const auto phase = initial.types[type].live_phase + source.phase;
    const auto& links = initial.phases[phase].cycle;
    if (links.end_link - links.first_link != 1 ||
        initial.links[links.first_link].destination != static_cast<int>(source.exit_phase))
        throw std::invalid_argument("Replication requires a phase with one configured exit in " + definition.name);
    const auto lookup = [&](const std::string& name) {
        const auto found = indices.find(name);
        if (found == indices.end())
            throw std::invalid_argument("Unknown replication pool " + name + " in " + definition.name);
        return found->second.value;
    };
    const auto death = definition.phenotype.death.find_death_model_index(PhysiCell_constants::apoptosis_death_model);
    return {
        phase, links.first_link, lookup(source.nucleotide),
        source.analog.empty() ? no_chemical_index : lookup(source.analog), static_cast<unsigned int>(death),
        real(source.target), real(source.rate), real(source.analog_weight),
        real(source.stress_per_fmol), real(source.shortage_stress_per_fmol), real(source.repair_rate),
        real(source.arrest_threshold), real(source.recovery_threshold), real(source.death_rate_per_stress),
        real(source.initial_progress), real(source.initial_stress),
    };
}
}
