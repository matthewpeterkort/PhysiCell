#include "simulation/intracellular/setup/inputs.h"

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

unsigned int Chemistry_Inputs::phase(unsigned int index) const
{
    if (index >= phase_count || index > std::numeric_limits<unsigned int>::max() - live_phase)
        throw std::invalid_argument("Unknown intracellular chemistry phase " + std::to_string(index));
    return live_phase + index;
}

unsigned int Chemistry_Inputs::internal(const std::string& name) const
{
    const auto item = indices.find(name);
    if (item == indices.end() || !chemistry.species[item->second.value].substrate.empty())
        throw std::invalid_argument("Expected an internal chemical pool: " + name);
    return item->second.value;
}

chemical_regulator Chemistry_Inputs::resolve(const Reaction_Regulator& source) const
{
    chemical_regulator result{regulator_source::pressure, source.activates, 0, real(source.half), real(source.hill)};
    std::string_view units = "none";
    if (source.source == "species")
    {
        const auto found = indices.find(source.name);
        if (found == indices.end())
            throw std::invalid_argument("Unknown regulatory species " + source.name);
        const auto measure = chemistry.species[found->second.value].compartment;
        result.source = measure == primitives::Compartment::nucleus ? regulator_source::nuclear_species :
                        measure == primitives::Compartment::cytoplasm ? regulator_source::cytoplasmic_species :
                        regulator_source::species;
        result.index = found->second.value;
        units = "mM";
    }
    else if (source.source == "substrate")
    {
        const auto index = field.find_density_index(source.name);
        if (index < 0)
            throw std::invalid_argument("Unknown regulatory substrate " + source.name);
        result.source = regulator_source::substrate;
        result.index = index;
        units = field.density_units[index];
    }
    else if (source.source == "unattached_units" || source.source == "chromosome_imbalance" ||
             source.source == "missegregated_units")
    {
        if (!chemistry.mitosis) throw std::invalid_argument(source.source + " requires mitosis");
        result.source = source.source == "unattached_units" ? regulator_source::unattached_units :
                        source.source == "chromosome_imbalance" ? regulator_source::chromosome_imbalance :
                        regulator_source::missegregated_units;
        units = "groups";
    }
    else if (source.source == "basal_traction")
    {
        if (!has_traction)
            throw std::invalid_argument("basal_traction requires spreading.traction");
        result.source = regulator_source::basal_traction;
        units = "pN";
    }
    else if (source.source == "membrane_contacts")
    {
        result.source = regulator_source::membrane_contacts;
        units = "cells";
    }
    else if (source.source == "lesion")
    {
        const auto& classes = chemistry.lesion_classes;
        const auto it = std::find_if(classes.begin(), classes.end(),
                                     [&](const auto& c) { return c.lesion_class == source.name; });
        if (it == classes.end()) throw std::invalid_argument("Unknown lesion class " + source.name);
        result.source = regulator_source::lesion;
        result.index = checked_index(it - classes.begin(), "Lesion index");
        units = "lesions";
    }
    else if (source.source == "dna_damage")
    {
        if (!chemistry.dna_damage)
            throw std::invalid_argument("DNA damage regulator requires dna_damage");
        result.source = regulator_source::dna_damage;
        units = "lesions";
    }
    else if (source.source == "stalled_forks" || source.source == "inherited_loci")
    {
        const bool stalled = source.source == "stalled_forks";
        if (!chemistry.replication || !chemistry.replication->forks ||
            (!stalled && !chemistry.replication->forks->can_collapse()))
            throw std::invalid_argument("Missing replication forks or tract carryover for " + source.source);
        result.source = stalled ? regulator_source::stalled_forks : regulator_source::inherited_loci;
        units = stalled ? "forks" : "loci";
    }
    else if (source.source == "replication_stress")
    {
        if (!chemistry.replication)
            throw std::invalid_argument("Replication stress regulator requires replication");
        result.source = regulator_source::replication_stress;
    }
    else if (source.source == "maintenance_shortfall")
    {
        if (!coupling || !coupling->maintenance_memory_min || coupling->maintenance_fmol_per_min <= 0)
            throw std::invalid_argument("maintenance_shortfall requires coupled ATP maintenance and memory");
        result.source = regulator_source::maintenance_shortfall;
    }
    else if (source.source != "pressure")
        throw std::invalid_argument("Unknown regulator source " + source.source);
    if (source.units != units)
        throw std::invalid_argument("Regulator for " + source.source + " " + source.name +
                                    " requires units " + std::string(units));
    return result;
}

regulator_range Chemistry_Inputs::pack(chemistry_program& program, const Reaction_Regulators& regulators) const
{
    const auto first = checked_index(program.regulators.size(), "Chemical regulator offset");
    for (const auto& regulator : regulators)
    {
        const auto packed = resolve(regulator);
        program.needs_pressure |= packed.source == regulator_source::pressure;
        program.tracks_contacts |= packed.source == regulator_source::membrane_contacts;
        checked_index(program.regulators.size(), "Chemical regulator count");
        program.regulators.push_back(packed);
    }
    return {first, checked_index(program.regulators.size(), "Chemical regulator end")};
}
}
