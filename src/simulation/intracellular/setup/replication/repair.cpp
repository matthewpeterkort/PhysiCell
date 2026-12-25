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

dna_damage_parameters pack_damage(chemistry_program& program, const Chemistry_Inputs& inputs,
                                   const DNA_Damage_Config& damage)
{
    const auto& replication = inputs.chemistry.replication;
    if ((damage.synthesis_yield || damage.shortage_yield || damage.analog_yield) && !replication)
        throw std::invalid_argument("Replication-linked DNA damage requires replication");
    if (damage.collapse_yield && (!replication || !replication->forks || !replication->forks->can_collapse()))
        throw std::invalid_argument("Lesions per collapse require a fork collapse mechanism");
    if (damage.analog_yield && replication->analog.empty())
        throw std::invalid_argument("Analog damage requires a replication analog");
    return {real(damage.initial), real(damage.induction), real(damage.repair), real(damage.daughter_fraction),
            real(damage.synthesis_yield), real(damage.analog_yield), real(damage.shortage_yield),
            inputs.pack(program, damage.induction_regulators), inputs.pack(program, damage.repair_regulators),
            real(damage.collapse_yield)};
}

void pack_lesions(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile, const std::string& type)
{
    auto& names = program.lesion_columns;
    const auto append = [&](const std::string& name) {
        const auto column = checked_index(names.size(), "Lesion column");
        if (std::find(names.begin(), names.end(), name) != names.end())
            throw std::invalid_argument("Conflicting lesion readout " + name);
        names.push_back(name);
        return column;
    };
    const auto column = [&](const std::string& name) {
        const auto& pool = program.species[profile.species_first + inputs.internal(name)];
        if (pool.counted || pool.partition.mode == chemical_partition_mode::binomial)
            throw std::invalid_argument("Lesion repair needs continuous internal pools");
        return pool.column;
    };
    std::map<std::string, double> turnover;
    std::map<unsigned int, unsigned int> remainder;
    const auto balance = [&](unsigned int pool) {
        auto [it, inserted] = remainder.try_emplace(pool, 0);
        if (inserted) it->second = append("repair_carrier_" + std::to_string(pool) + "." + type);
        return it->second;
    };
    std::map<std::string, std::string> products;
    std::set<std::string> spent;
    bool collapse = false, cleavage = false, analog = false, shortage = false, synthesis = false;
    profile.lesion_first = checked_index(program.lesion_classes.size(), "Lesion offset");
    for (const auto& source : inputs.chemistry.lesion_classes)
    {
        if ((source.collapse_yield && collapse) || (source.cleavage_yield && cleavage) ||
            (source.synthesis_yield && synthesis) || (source.analog_yield && analog) ||
            (source.shortage_yield && shortage))
            throw std::invalid_argument("Repeated lesion source");
        collapse |= source.collapse_yield > 0;
        cleavage |= source.cleavage_yield > 0;
        synthesis |= source.synthesis_yield > 0;
        analog |= source.analog_yield > 0;
        shortage |= source.shortage_yield > 0;
        const auto& r = inputs.chemistry.replication;
        if (source.cleavage_yield && (!r || !r->forks || !r->forks->cleavage))
            throw std::invalid_argument("Cleavage yield requires a fork cleavage route");
        auto& p = program.lesion_classes.emplace_back();
        p.kinetics = pack_damage(program, inputs, source);
        p.cleavage_yield = real(source.cleavage_yield);
        p.column = append("dna_lesions_" + type + "." + source.lesion_class);
        append("dna_formed_" + type + "." + source.lesion_class);
        append("dna_repaired_" + type + "." + source.lesion_class);
        p.route_first = checked_index(program.repairs.size(), "Repair offset");
        for (const auto& route : source.routes)
        {
            if (turnover.emplace(route.enzyme, route.turnover).first->second != route.turnover)
                throw std::invalid_argument("Shared repair enzyme requires one turnover rate");
            auto& out = program.repairs.emplace_back();
            out.column = append("dna_repair_" + type + "." + source.lesion_class + "_" + route.name);
            out.enzyme = column(route.enzyme);
            out.turnover = real(route.turnover);
            out.rate = real(route.rate);
            out.regulators = inputs.pack(program, route.regulators);
            if (route.phase) out.phase = inputs.phase(*route.phase);
            if (!route.cost) continue;
            const auto& a = inputs.chemistry.species[inputs.internal(route.energy_pool)].inventory;
            const auto& b = inputs.chemistry.species[inputs.internal(route.spent_energy_pool)].inventory;
            if (a.empty() || !std::is_permutation(a.begin(), a.end(), b.begin(), b.end()) ||
                products.emplace(route.energy_pool, route.spent_energy_pool).first->second != route.spent_energy_pool)
                throw std::invalid_argument("Repair carriers require matching inventories and one product");
            spent.insert(route.spent_energy_pool);
            out.energy = column(route.energy_pool);
            out.spent = column(route.spent_energy_pool);
            out.cost = real(route.cost);
            out.free_low = balance(out.energy);
            out.spent_low = balance(out.spent);
        }
        p.route_end = checked_index(program.repairs.size(), "Repair count");
    }
    for (const auto& pair : products)
        if (spent.contains(pair.first) || turnover.contains(pair.first) || turnover.contains(pair.second))
            throw std::invalid_argument("Overlapping enzyme and carrier roles in lesion repair");
    profile.lesion_end = checked_index(program.lesion_classes.size(), "Lesion count");
}
}
