#include "simulation/intracellular/setup/reaction_builder.h"
#include "simulation/intracellular/setup/pack.h"
#include "simulation/intracellular/setup/draw_key.h"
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

// A conducting complex is the product of one binary association. The
// original reactions retain their regulators, flux columns and inventory.
void Reaction_Builder::pack_pore_assembly(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& name = inputs.chemistry.apoptosis->pore;
    const auto index = inputs.internal(name);
    auto& pore = program.species[profile.species_first + index];
    const double initial = inputs.chemistry.species[index].initial_amount * molecules_per_fmol;
    if (initial > maximum_counted_molecules || std::abs(initial - std::nearbyint(initial)) > 1e-8 ||
        pore.partition.group || pore.counted)
        throw std::invalid_argument("Stochastic pores require whole initial molecules and automatic binomial partition");
    const auto key = stable_partition_key("pore:" + name);
    chemical_reaction* assembly{};
    chemical_reaction* loss{};
    for (unsigned i = 0; i < profile.reaction_count; ++i)
    {
        auto& r = program.reactions_[profile.reaction_first + i];
        if (r.counted && r.count_key == key)
            throw std::invalid_argument("Duplicate stochastic molecule stream for " + name);
        for (auto j = r.first; j < r.end; ++j)
        {
            if (program.terms()[j].species.value != index) continue;
            const bool binds = j >= r.products;
            auto& channel = binds ? assembly : loss;
            const bool valid = binds ? r.law == chemical_rate::mass_action && r.end == r.products + 1 :
                r.law == chemical_rate::first_order && r.driver == index && r.products == r.first + 1;
            if (channel || !valid || r.action != production_action::none || program.terms()[j].coefficient != 1)
                throw std::invalid_argument("Stochastic pores need one binary association and its first-order reverse");
            channel = &r;
        }
    }
    if (!assembly || !loss)
        throw std::invalid_argument("Stochastic pores need one binary association and its first-order reverse");
    const auto& a = program.terms()[assembly->first];
    const auto& b = program.terms()[assembly->first + 1];
    const auto returned = [&](unsigned pool) {
        double amount = 0;
        for (auto i = loss->products; i < loss->end; ++i)
            if (program.terms()[i].species.value == pool) amount += program.terms()[i].coefficient;
        return amount;
    };
    const bool homodimer = a.species.value == b.species.value;
    const unsigned distinct = homodimer ? 1 : 2;
    const unsigned copies = homodimer ? 2 : 1;
    if (a.species.value == index || b.species.value == index || loss->end - loss->products != distinct ||
        returned(a.species.value) != copies || returned(b.species.value) != copies)
        throw std::invalid_argument("Pore dissociation must return both binding partners");
    for (auto* r : {assembly, loss})
    {
        r->counted = true;
        r->count_key = key;
    }
    pore.counted = true;
    pore.partition = {.group = 1, .mode = chemical_partition_mode::binomial, .draw_key = key};
    profile.synthesis.counted = true;
    profile.partitions = true;
}

apoptosis_parameters pack_apoptosis(const Chemistry_Inputs& inputs, const Intrinsic_Apoptosis_Config& a,
                                     const Population_Setup& initial, unsigned int type, Cell_Definition& definition)
{
    const auto& program = initial.chemistry;
    std::set<unsigned int> assigned;
    const auto column = [&](const std::string& name) {
        const auto index = inputs.internal(name);
        if (!assigned.insert(index).second || inputs.chemistry.species[index].inventory.empty())
            throw std::invalid_argument("Intrinsic apoptosis requires distinct, inventoried protein pools: " + name);
        return program.species[program.profiles[type].species_first + index].column;
    };
    const auto inventory = [&](const std::string& name) {
        std::map<std::string, double> weights;
        for (const auto& [key, value] : inputs.chemistry.species[inputs.internal(name)].inventory)
            weights[key] += value;
        return weights;
    };
    auto complex = inventory(a.apaf);
    for (const auto& [key, value] : inventory(a.cytosolic_c))
        complex[key] += value;
    auto active9 = inventory(a.pro9);
    if (a.caspase9_timer)
    {
        if (inventory(a.caspase9_timer->released9) != active9)
            throw std::invalid_argument("Released caspase-9 must preserve the procaspase inventory");
        for (const auto& [key, value] : complex)
            active9[key] += a.subunits * value;
    }
    if (inventory(a.mitochondrial_c) != inventory(a.cytosolic_c) || inventory(a.loaded_apaf) != complex ||
        active9 != inventory(a.active9) || inventory(a.pro3) != inventory(a.active3))
        throw std::invalid_argument("Intrinsic apoptosis transfer would violate protein inventory");
    unsigned int death_model = no_chemical_index;
    if (a.irreversible)
    {
        const int index = definition.phenotype.death.find_death_model_index(PhysiCell_constants::apoptosis_death_model);
        if (index < 0 || static_cast<unsigned int>(index) >= resident_death_models ||
            (inputs.chemistry.replication && inputs.chemistry.replication->death_rate_per_stress))
            throw std::invalid_argument("Execution requires an apoptosis model without a competing stress hazard");
        death_model = index;
    }
    return {column(a.pore), column(a.mitochondrial_c), column(a.cytosolic_c), column(a.apaf), column(a.loaded_apaf),
            column(a.pro9), column(a.active9), column(a.pro3), column(a.active3), death_model,
            real(a.mitochondrial_fraction), real(a.cytosolic_fraction), real(a.conductance), real(a.assembly),
            real(a.activate9), real(a.activate3), real(a.subunits), real(a.sites), real(a.cleavage), a.pore_counting == Pore_Counting::whole,
            a.caspase9_timer ? column(a.caspase9_timer->released9) : no_chemical_index,
            a.caspase9_timer ? real(a.caspase9_timer->release_per_min) : real(0)};
}
}
