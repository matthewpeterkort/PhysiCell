#include "simulation/intracellular/setup/reaction_builder.h"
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

fork_parameters pack_forks(const Chemistry_Inputs& inputs, const Replication_Forks_Config& f,
                           const Population_Setup& initial, unsigned int type)
{
    const auto& replication = *inputs.chemistry.replication;
    const auto entry = inputs.phase(f.entry_phase);
    const auto& cycle = initial.phases[entry].cycle;
    if ((inputs.chemistry.molecular_checkpoint && inputs.chemistry.molecular_checkpoint->phase == f.entry_phase) ||
        cycle.divide || cycle.remove ||
        cycle.end_link - cycle.first_link != 1 ||
        initial.links[cycle.first_link].destination != static_cast<int>(replication.phase))
        throw std::invalid_argument("Origin firing requires sole control of a single non-dividing transition into S");
    const auto& packed = initial.types[type];
    const auto& growth = packed.growth;
    if (!f.entry_phase && (growth.nutrient.half || growth.crowding.half || growth.biomass.half))
        throw std::invalid_argument("Origin firing conflicts with growth control");
    for (auto i = packed.first_rule; i < packed.last_rule; ++i)
    {
        const auto target = initial.rule_program.rules[i].target;
        if (target.behavior == resident_behavior::cycle_entry && target.index == f.entry_phase)
            throw std::invalid_argument("Origin firing conflicts with a cycle rule");
    }
    const auto resolve = [&](const std::string& name) {
        return name.empty() ? no_chemical_index : inputs.internal(name);
    };
    fork_parameters result{entry, cycle.first_link, resolve(f.licensing_kinase), resolve(f.early_kinase), resolve(f.late_kinase),
            real(f.licensed_origins), real(f.initial_fired), real(f.nucleotides_per_bp / molecules_per_fmol),
            real(f.speed), real(f.phosphorylate), real(f.dephosphorylate), real(f.initial_phosphorylated),
            real(f.early_rate), real(f.late_rate), real(f.stall), real(f.stall_per_analog), real(f.restart),
            real(f.collapse), real(f.bp_per_collapse), real(f.fill_speed), real(f.daughter_fraction)};
    result.max_concurrent_forks = real(f.max_concurrent_forks);
    if (f.origin_licensing)
    {
        const auto& loading = *f.origin_licensing;
        const auto free = inputs.internal(loading.free_helicase);
        const auto bound = inputs.internal(loading.loaded_helicase);
        const auto& species = inputs.chemistry.species;
        if (free == bound || species[free].inventory.empty() ||
            !std::is_permutation(species[free].inventory.begin(), species[free].inventory.end(),
                                 species[bound].inventory.begin(), species[bound].inventory.end()))
            throw std::invalid_argument("Origin licensing requires distinct pools with equal helicase inventories");
        for (const auto& reaction : inputs.chemistry.reactions)
        {
            const auto loads = [&](const auto& term) { return term.first == loading.loaded_helicase; };
            if (std::any_of(reaction.reactants.begin(), reaction.reactants.end(), loads) ||
                (std::any_of(reaction.products.begin(), reaction.products.end(), loads) &&
                 (reaction.phase != f.entry_phase || reaction.external)))
                throw std::invalid_argument("Loaded helicase requires conserved loading in the entry phase");
        }
        const auto offset = initial.chemistry.profiles[type].species_first;
        result.loading = {initial.chemistry.species[offset + free].column,
                          initial.chemistry.species[offset + bound].column,
                          real(molecules_per_fmol / loading.helicases_per_origin), real(loading.minimum_loaded_origins)};
        if (loading.limit_loading)
        {
            auto& limit = result.loading;
            limit.loaded_pool = bound;
            limit.limit_fmol = result.origins / limit.sites_per_fmol;
            if (real(species[bound].initial_amount) > limit.limit_fmol)
                throw std::invalid_argument("Initial loading exceeds physical origin capacity");
            const auto& profile = initial.chemistry.profiles[type];
            for (unsigned int r = 0; r < profile.reaction_count; ++r)
            {
                const auto& reaction = initial.chemistry.reactions()[profile.reaction_first + r];
                for (auto j = reaction.products; j < reaction.end; ++j)
                {
                    const auto& term = initial.chemistry.terms()[j];
                    if (term.species.value != bound) continue;
                    if (limit.loading_reaction != no_chemical_index)
                        throw std::invalid_argument("Physical origin capacity requires a single loading reaction");
                    limit.loading_reaction = r;
                    limit.yield = term.coefficient;
                }
            }
            if (limit.loading_reaction == no_chemical_index)
                throw std::invalid_argument("Missing physical origin loading reaction");
        }
        if (result.loading.available(real(species[bound].initial_amount), result.origins) < result.initial_fired)
            throw std::invalid_argument("Initial fired origins exceed the loaded helicase supply");
    }
    return result;
}

void pack_fork_recovery(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& replication = *inputs.chemistry.replication;
    const auto& config = replication.forks->recovery;
    if (!config)
        return;
    auto& recovery = profile.forks.recovery;
    recovery = {.enabled = true, .shortage_restart = real(config->shortage_restart),
                .shortage_collapse = real(config->shortage_collapse), .analog_repair = real(config->analog_repair),
                .analog_collapse = real(config->analog_collapse)};
    if (config->analog_repair)
    {
        const auto product = inputs.internal(config->excised_analog);
        const auto analog = inputs.internal(replication.analog);
        const auto& species = inputs.chemistry.species;
        if (product == analog || product == profile.replication.nucleotide ||
            std::any_of(replication.forks->additional_nucleotides_per_bp.begin(),
                        replication.forks->additional_nucleotides_per_bp.end(),
                        [&](const auto& term) { return term.first == config->excised_analog; }) ||
            species[analog].inventory.empty() ||
            !std::is_permutation(species[analog].inventory.begin(), species[analog].inventory.end(),
                                 species[product].inventory.begin(), species[product].inventory.end()))
            throw std::invalid_argument("Excised analog requires a distinct internal pool with the analog inventory");
        recovery.excised_analog = product;
        const auto& free = program.species[profile.species_first + profile.replication.nucleotide];
        recovery.free_column = free.column;
        recovery.membrane_free = free.membrane;
        recovery.product_column = program.species[profile.species_first + product].column;
        recovery.repair_regulators = inputs.pack(program, config->repair_regulators);
    }
    program.tracks_fork_recovery = true;
}

void pack_response(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& r = *inputs.chemistry.replication;
    const auto& f = *r.forks;
    std::set<std::string> used{r.nucleotide, r.analog};
    for (const auto& term : f.additional_nucleotides_per_bp) used.insert(term.first);
    if (f.recovery) used.insert(f.recovery->excised_analog);
    const auto column = [&](const std::string& pool) {
        if (!used.insert(pool).second)
            throw std::invalid_argument("Expected distinct internal fork pool " + pool);
        return program.species[profile.species_first + inputs.internal(pool)].column;
    };
    if (const auto& c = f.polymerase)
        profile.forks.polymerase = {column(c->enzyme), real(c->nucleotide_km_mM), real(c->analog_km_mM),
                                    real(c->nucleotide_kcat_per_min), real(c->analog_kcat_per_min)};
    if (!f.tolerance && !f.repriming && !f.remodeling && !f.termination) return;
    program.tracks_response = true;
    auto& packed = profile.forks;
    if (f.termination)
    {
        double nt_per_bp = f.nucleotides_per_bp;
        for (const auto& term : f.additional_nucleotides_per_bp) nt_per_bp += term.second;
        packed.primary_per_nt = real(f.nucleotides_per_bp / nt_per_bp / molecules_per_fmol);
        packed.delayed = f.termination->extension_nt == 1;
        packed.extension_per_min = real(f.termination->extension_per_min);
    }
    if (packed.nucleotide_count > 3)
        throw std::invalid_argument("Fork response supports up to four natural DNA bases");
    for (unsigned i = 0; i < packed.nucleotide_count; ++i)
        packed.auxiliary[i] = program.terms()[packed.nucleotide_first + i].species.value;
    if (!r.analog.empty())
        packed.auxiliary[3] = program.species[profile.species_first + inputs.internal(r.analog)].column;
    const auto& primary = program.species[profile.species_first + profile.replication.nucleotide];
    packed.recovery.free_column = primary.column;
    packed.recovery.membrane_free = primary.membrane;
    const auto pair = [&](const std::string& source, const std::string& product, bool bound) {
        const auto& a = inputs.chemistry.species[inputs.internal(source)];
        const auto& b = inputs.chemistry.species[inputs.internal(product)];
        if (!std::is_permutation(a.inventory.begin(), a.inventory.end(), b.inventory.begin(), b.inventory.end()))
            throw std::invalid_argument("Fork transfer must preserve inventory for " + source);
        if (!bound) return;
        const auto touches = [&](const Chemical_Terms& terms) {
            return std::any_of(terms.begin(), terms.end(), [&](const auto& term) { return term.first == product; });
        };
        if (b.initial_amount) throw std::invalid_argument("Bound fork pool must start empty");
        for (const auto& reaction : inputs.chemistry.reactions)
            if (touches(reaction.reactants) || touches(reaction.products))
                throw std::invalid_argument("Bound pool belongs exclusively to fork transitions");
    };
    if (const auto& c = f.tolerance)
    {
        auto& p = profile.forks.tolerance;
        p.polymerase = column(c->polymerase);
        p.bound_polymerase = column(c->bound_polymerase);
        p.recruitment_per_mM_min = real(c->recruitment_per_mM_min);
        p.release_per_min = real(c->release_per_min);
        p.tract_bp = real(c->tract_bp);
        p.speed_bp_per_min = real(c->speed_bp_per_min);
        p.regulators = inputs.pack(program, c->regulators);
        p.extension_regulators = inputs.pack(program, c->extension_regulators);
        if (c->handoff_per_mM_min)
        {
            program.tracks_handoff = p.handoff = true;
            p.handoff_per_mM_min = real(*c->handoff_per_mM_min);
        }
        pair(c->polymerase, c->bound_polymerase, true);
    }
    if (const auto& c = f.repriming)
    {
        auto& p = profile.forks.repriming;
        p.primase = column(c->primase);
        p.fill_enzyme = column(c->fill_enzyme);
        p.recruitment_per_mM_min = real(c->recruitment_per_mM_min);
        p.gap_bp = real(c->gap_bp);
        p.fill_bp_per_min = real(c->fill_bp_per_min);
        p.regulators = inputs.pack(program, c->regulators);
        p.carry = c->exit_policy == "carry";
    }
    if (const auto& c = f.cleavage)
        profile.forks.cleavage = {column(c->nuclease), real(c->rate), real(c->turnover),
                                  inputs.pack(program, c->regulators)};
    if (const auto& c = f.remodeling)
    {
        auto& p = profile.forks.remodeling;
        p.remodeler = column(c->remodeler);
        p.restorer = column(c->restorer);
        p.protector = column(c->protector);
        p.bound_protector = column(c->bound_protector);
        p.nuclease = column(c->nuclease);
        p.energy_pool = column(c->energy_pool);
        packed.auxiliary[4] = p.energy_pool;
        p.spent_energy_pool = column(c->spent_energy_pool);
        p.reversal_per_mM_min = real(c->reversal_per_mM_min);
        p.restore_per_mM_min = real(c->restore_per_mM_min);
        p.binding_per_mM_min = real(c->binding_per_mM_min);
        p.release_per_min = real(c->release_per_min);
        p.collapse_per_min = real(c->collapse_per_min);
        p.degradation_bp_per_min = real(c->degradation_bp_per_min);
        p.accessible_bp = real(c->accessible_bp);
        p.atp_per_reversal = real(c->atp_per_reversal);
        p.atp_per_restoration = real(c->atp_per_restoration);
        p.nuclease_turnover_per_min = real(c->nuclease_turnover_per_min);
        p.regulators = inputs.pack(program, c->regulators);
        p.obstruction = c->obstruction == "basal" ? fork_obstruction::basal :
                        c->obstruction == "analog" ? fork_obstruction::analog : fork_obstruction::shortage;
        pair(c->protector, c->bound_protector, true);
        pair(c->energy_pool, c->spent_energy_pool, false);
        const auto product = [&](const std::string& source) {
            for (const auto& [key, name] : c->products)
                if (source == key)
                {
                    pair(key, name, false);
                    return column(name);
                }
            throw std::invalid_argument("Missing degradation product for " + source);
        };
        p.primary_product = product(r.nucleotide);
        if (!r.analog.empty()) p.analog_product = product(r.analog);
        p.extra_products = checked_index(program.terms().size(), "Tract products");
        for (const auto& term : f.additional_nucleotides_per_bp)
            Reaction_Builder::append_replication_term(program, product(term.first), real(term.second / molecules_per_fmol));
        if (c->products.size() != f.additional_nucleotides_per_bp.size() + 1 + !r.analog.empty())
            throw std::invalid_argument("Unexpected tract product");
    }
}

void pack_nucleotides(chemistry_program& program, const Chemistry_Inputs& inputs, chemical_profile& profile)
{
    const auto& replication = *inputs.chemistry.replication;
    const auto& forks = *replication.forks;
    if (forks.additional_nucleotides_per_bp.empty())
        return;
    std::set<std::string> pools{replication.nucleotide, replication.analog};
    profile.forks.nucleotide_first = checked_index(program.terms().size(), "Replication term offset");
    for (const auto& [pool, per_bp] : forks.additional_nucleotides_per_bp)
    {
        if (!pools.insert(pool).second)
            throw std::invalid_argument("Replication requires distinct nucleotide and analog pools");
        const auto index = inputs.internal(pool);
        const auto column = program.species[profile.species_first + index].column;
        const real amount = real(forks.template_bp * per_bp / molecules_per_fmol);
        if (!std::isnormal(amount))
            throw std::invalid_argument("Unrepresentable DNA amount for " + pool);
        Reaction_Builder::append_replication_term(program, column, amount);
    }
    profile.forks.nucleotide_count = checked_index(forks.additional_nucleotides_per_bp.size(), "Nucleotide count");
}
}
