#include "cell_config.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

namespace PhysiCell
{
namespace
{
unsigned int metabolic_substrate(const BioFVM::Microenvironment& field, const std::string& name,
                                 const std::string& cell_name)
{
    const auto index = field.find_density_index(name);
    if (name.empty() || index < 0)
        throw std::invalid_argument("Unknown metabolic substrate '" + name + "' for " + cell_name);
    return static_cast<unsigned int>(index);
}

Membrane_Exchange read_membrane(const Cell_Definition& cell, Config_Node node,
                                const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "substrate" && key != "kin" && key != "kout" && key != "initial_concentration" &&
            key != "lysis_release_fraction" && key != "ingestion_transfer_fraction")
            throw std::invalid_argument("Unknown membrane setting " + key + " for " + cell.name);
    const auto substrate = metabolic_substrate(field, node.require("substrate").as_string(), cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(substrate))
        throw std::invalid_argument("Membrane exchange requires uptake of " +
                                    field.density_names[substrate] + " for " + cell.name);
    const auto kin = node.require("kin").as_double();
    const auto kout = node.require("kout").as_double();
    const auto initial = node.get("initial_concentration").as_double(0);
    const auto release = node.get("lysis_release_fraction").as_double(0);
    const auto transfer = node.get("ingestion_transfer_fraction").as_double(0);
    for (const auto& [label, value, allow_zero] : std::array{
             std::tuple{"kin", kin, false}, std::tuple{"kout", kout, false},
             std::tuple{"initial_concentration", initial, true},
             std::tuple{"lysis_release_fraction", release, true},
             std::tuple{"ingestion_transfer_fraction", transfer, true}})
    {
        if (!std::isfinite(value) || value < 0 || (!allow_zero && value == 0) ||
            value > BioFVM::largest_real || (value != 0 && !std::isnormal(BioFVM::real(value))))
            throw std::invalid_argument(std::string("Membrane ") + label +
                                        (allow_zero ? " must be finite and nonnegative for " : " must be positive for ") +
                                        cell.name);
    }
    if (release > 1 || transfer > 1)
        throw std::invalid_argument("Membrane release and transfer fractions must be between zero and one for " + cell.name);
    return {substrate, kin, kout, initial, release, transfer};
}

Glycolysis read_glycolysis(const Cell_Definition& cell, Config_Node node, const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
    {
        if (key == "hypoxic_uptake_factor")
            throw std::invalid_argument("Glycolysis hypoxic_uptake_factor moved to uptake[].hypoxic_uptake_factor for " +
                                        cell.name);
        if (key != "glucose" && key != "lactate" && key != "lactate_per_glucose" &&
            key != "hypoxic_lactate_per_glucose" && key != "acid" && key != "acid_per_lactate")
            throw std::invalid_argument("Unknown glycolysis setting " + key + " for " + cell.name);
    }

    const auto glucose = metabolic_substrate(field, node.require("glucose").as_string(), cell.name);
    const auto lactate = metabolic_substrate(field, node.require("lactate").as_string(), cell.name);
    if (glucose == lactate)
        throw std::invalid_argument("Glucose and lactate must be different substrates for " + cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(glucose))
        throw std::invalid_argument("Glycolysis requires uptake of " + field.density_names[glucose] + " for " + cell.name);

    const auto yield = node.require("lactate_per_glucose").as_double();
    const auto hypoxic_yield = node.get("hypoxic_lactate_per_glucose").as_double(yield);
    if (!std::isfinite(yield) || !std::isfinite(hypoxic_yield) ||
        yield < 0 || yield > 2 || hypoxic_yield < 0 || hypoxic_yield > 2)
        throw std::invalid_argument("Lactate per glucose must be between zero and two for " + cell.name);
    const auto acid_node = node.get("acid");
    const auto acid_per_node = node.get("acid_per_lactate");
    if (static_cast<bool>(acid_node) != static_cast<bool>(acid_per_node))
        throw std::invalid_argument("Glycolysis acid and acid_per_lactate must be specified together for " + cell.name);
    bool has_acid = false;
    unsigned int acid = 0;
    double acid_per = 0;
    if (acid_node)
    {
        acid = metabolic_substrate(field, acid_node.as_string(), cell.name);
        if (acid == glucose || acid == lactate)
            throw std::invalid_argument("Glycolysis acid must differ from glucose and lactate for " + cell.name);
        acid_per = acid_per_node.as_double();
        if (!std::isfinite(acid_per) || !(acid_per > 0) || acid_per > BioFVM::largest_real ||
            !std::isnormal(BioFVM::real(acid_per)))
            throw std::invalid_argument("Glycolysis acid_per_lactate must be finite and positive for " + cell.name);
        has_acid = true;
    }
    return {glucose, lactate, yield, hypoxic_yield, has_acid, acid, acid_per};
}

Conversion read_conversion(const Cell_Definition& cell, Config_Node node, const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "substrate" && key != "product" && key != "yield_per_uptake" &&
            key != "hypoxic_yield_per_uptake")
            throw std::invalid_argument("Unknown conversion setting " + key + " for " + cell.name);

    const auto substrate = metabolic_substrate(field, node.require("substrate").as_string(), cell.name);
    const auto product = metabolic_substrate(field, node.require("product").as_string(), cell.name);
    if (substrate == product)
        throw std::invalid_argument("Conversion substrate and product must be different for " + cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(substrate))
        throw std::invalid_argument("Conversion requires uptake of " + field.density_names[substrate] + " for " + cell.name);
    const auto yield = node.require("yield_per_uptake").as_double();
    const auto hypoxic_yield = node.get("hypoxic_yield_per_uptake").as_double(yield);
    if (!std::isfinite(yield) || yield < 0 || yield > BioFVM::largest_real ||
        !std::isfinite(hypoxic_yield) || hypoxic_yield < 0 || hypoxic_yield > BioFVM::largest_real)
        throw std::invalid_argument("Conversion yield_per_uptake must be finite and nonnegative for " + cell.name);
    return {substrate, product, yield, hypoxic_yield};
}
}

ATP_Accounting read_atp(const Cell_Definition& cell, Config_Node node,
                         const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "oxygen" && key != "lactate" && key != "p_to_o2" && key != "leak_weight" &&
            key != "atp_linked_fraction" && key != "leak_fraction" &&
            key != "glycolytic_atp_per_lactate")
            throw std::invalid_argument("Unknown ATP setting " + key + " for " + cell.name);
    const auto oxygen = metabolic_substrate(field, node.require("oxygen").as_string(), cell.name);
    const auto lactate = metabolic_substrate(field, node.require("lactate").as_string(), cell.name);
    if (oxygen == lactate)
        throw std::invalid_argument("ATP oxygen and lactate must be different substrates for " + cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(oxygen))
        throw std::invalid_argument("ATP accounting requires uptake of " + field.density_names[oxygen] + " for " + cell.name);
    const bool releases_lactate = (cell.phenotype.glycolysis && cell.phenotype.glycolysis->lactate == lactate) ||
        std::any_of(cell.phenotype.conversions.begin(), cell.phenotype.conversions.end(),
                    [&](const auto& pathway) { return pathway.product == lactate; });
    if (!releases_lactate)
        throw std::invalid_argument("ATP accounting requires release of " + field.density_names[lactate] + " for " + cell.name);
    const auto p_to_o2 = node.require("p_to_o2").as_double();
    const auto leak_weight = node.require("leak_weight").as_double();
    const auto linked = node.require("atp_linked_fraction").as_double();
    const auto leak = node.require("leak_fraction").as_double();
    const auto glycolytic = node.require("glycolytic_atp_per_lactate").as_double();
    if (!(p_to_o2 > 0 && p_to_o2 <= BioFVM::largest_real) || !std::isnormal(BioFVM::real(p_to_o2)))
        throw std::invalid_argument("ATP p_to_o2 must be positive for " + cell.name);
    for (const auto& [label, value] : std::array{
             std::tuple{"leak_weight", leak_weight}, std::tuple{"atp_linked_fraction", linked},
             std::tuple{"leak_fraction", leak}})
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument(std::string("ATP ") + label + " must be between zero and one for " + cell.name);
    if (linked + leak > 1.0 + 1e-12)
        throw std::invalid_argument("ATP linked and leak fractions cannot sum above one for " + cell.name);
    if (!std::isfinite(glycolytic) || glycolytic < 0 || glycolytic > BioFVM::largest_real)
        throw std::invalid_argument("ATP glycolytic_atp_per_lactate must be finite and nonnegative for " + cell.name);
    return {oxygen, lactate, p_to_o2, leak_weight, linked, leak, glycolytic};
}

Biosynthesis read_biosynthesis(const Cell_Definition& cell, Config_Node node,
                              const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "stoichiometry" && key != "maintenance" && key != "requested_biomass_rate" &&
            key != "volume_per_biomass_fmol")
            throw std::invalid_argument("Unknown biosynthesis setting " + key + " for " + cell.name);
    Biosynthesis result;
    for (const auto entry : node.require("stoichiometry").items())
    {
        for (const auto& [key, value] : entry.members())
            if (key != "substrate" && key != "coefficient")
                throw std::invalid_argument("Unknown biosynthesis stoichiometry setting " + key + " for " + cell.name);
        const auto name = entry.require("substrate").as_string();
        const auto substrate = metabolic_substrate(field, name, cell.name);
        if (!cell.phenotype.metabolic_uptake.contains(substrate))
            throw std::invalid_argument("Biosynthesis requires uptake of " + std::string(name) + " for " + cell.name);
        const auto coefficient = entry.require("coefficient").as_double();
        if (!std::isfinite(coefficient) || !(coefficient > 0) || coefficient > BioFVM::largest_real ||
            !std::isnormal(BioFVM::real(coefficient)))
            throw std::invalid_argument("Biosynthesis coefficient must be finite and positive for " + cell.name);
        if (std::any_of(result.stoichiometry.begin(), result.stoichiometry.end(),
                        [&](const auto& item) { return item.substrate == substrate; }))
            throw std::invalid_argument("Specify biosynthesis stoichiometry only once per substrate for " + cell.name);
        result.stoichiometry.push_back({substrate, coefficient});
    }
    if (result.stoichiometry.empty())
        throw std::invalid_argument("Biosynthesis requires at least one stoichiometry component for " + cell.name);
    for (const auto entry : node.require("maintenance").items())
    {
        for (const auto& [key, value] : entry.members())
            if (key != "substrate" && key != "rate")
                throw std::invalid_argument("Unknown biosynthesis maintenance setting " + key + " for " + cell.name);
        const auto name = entry.require("substrate").as_string();
        const auto substrate = metabolic_substrate(field, name, cell.name);
        if (!cell.phenotype.metabolic_uptake.contains(substrate))
            throw std::invalid_argument("Biosynthesis requires uptake of " + std::string(name) + " for " + cell.name);
        const auto rate = entry.require("rate").as_double();
        if (!std::isfinite(rate) || rate < 0 || rate > BioFVM::largest_real ||
            (rate != 0 && !std::isnormal(BioFVM::real(rate))))
            throw std::invalid_argument("Biosynthesis maintenance rate must be finite and nonnegative for " + cell.name);
        if (std::any_of(result.maintenance.begin(), result.maintenance.end(),
                        [&](const auto& item) { return item.substrate == substrate; }))
            throw std::invalid_argument("Specify biosynthesis maintenance only once per substrate for " + cell.name);
        result.maintenance.push_back({substrate, rate});
    }
    const auto requested = node.require("requested_biomass_rate").as_double();
    if (!std::isfinite(requested) || requested < 0 || requested > BioFVM::largest_real ||
        (requested != 0 && !std::isnormal(BioFVM::real(requested))))
        throw std::invalid_argument("Biosynthesis requested_biomass_rate must be finite and nonnegative for " + cell.name);
    result.requested_biomass_rate = requested;
    if (const auto volume = node.get("volume_per_biomass_fmol"))
    {
        const auto per_biomass = volume.as_double();
        if (!std::isfinite(per_biomass) || !(per_biomass > 0) || per_biomass > BioFVM::largest_real ||
            !std::isnormal(BioFVM::real(per_biomass)))
            throw std::invalid_argument("Biosynthesis volume_per_biomass_fmol must be finite and positive for " + cell.name);
        result.volume_per_biomass_fmol = per_biomass;
    }
    return result;
}

Oxidation read_oxidation(const Cell_Definition& cell, Config_Node node,
                         const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "substrate" && key != "oxygen" && key != "product" &&
            key != "oxygen_per_substrate" && key != "product_per_substrate")
            throw std::invalid_argument("Unknown oxidation setting " + key + " for " + cell.name);
    const auto substrate = metabolic_substrate(field, node.require("substrate").as_string(), cell.name);
    const auto oxygen = metabolic_substrate(field, node.require("oxygen").as_string(), cell.name);
    const auto product = metabolic_substrate(field, node.require("product").as_string(), cell.name);
    if (substrate == oxygen || substrate == product || oxygen == product)
        throw std::invalid_argument("Oxidation substrate, oxygen and product must be different for " + cell.name);
    if (!cell.phenotype.metabolic_uptake.contains(substrate))
        throw std::invalid_argument("Oxidation requires uptake of " + field.density_names[substrate] + " for " + cell.name);
    if (std::none_of(cell.phenotype.membrane.begin(), cell.phenotype.membrane.end(),
                     [&](const auto& exchange) { return exchange.substrate == substrate; }))
        throw std::invalid_argument("Oxidation requires membrane exchange for " + field.density_names[substrate] + " for " + cell.name);
    const bool existing_product = (cell.phenotype.glycolysis &&
        (cell.phenotype.glycolysis->lactate == product ||
         (cell.phenotype.glycolysis->has_acid && cell.phenotype.glycolysis->acid == product))) ||
        std::any_of(cell.phenotype.conversions.begin(), cell.phenotype.conversions.end(),
                    [&](const auto& pathway) { return pathway.product == product; });
    if (existing_product)
        throw std::invalid_argument("Oxidation product conflicts with another release product for " + cell.name);
    const auto oxygen_per = node.require("oxygen_per_substrate").as_double();
    const auto product_per = node.require("product_per_substrate").as_double();
    if (!std::isfinite(oxygen_per) || !(oxygen_per > 0) || oxygen_per > BioFVM::largest_real ||
        !std::isnormal(BioFVM::real(oxygen_per)))
        throw std::invalid_argument("Oxidation oxygen_per_substrate must be finite and positive for " + cell.name);
    if (!std::isfinite(product_per) || product_per < 0 || product_per > BioFVM::largest_real)
        throw std::invalid_argument("Oxidation product_per_substrate must be finite and nonnegative for " + cell.name);
    return {substrate, oxygen, product, oxygen_per, product_per};
}

Carbon_Entry read_carbon_entry(const Cell_Definition& cell, Config_Node node,
                              const BioFVM::Microenvironment& field)
{
    for (const auto& [key, value] : node.members())
        if (key != "species" && key != "reactions")
            throw std::invalid_argument("Unknown carbon_entry setting " + key + " for " + cell.name);
    Carbon_Entry result;
    std::map<unsigned int, int> atoms;
    for (const auto entry : node.require("species").items())
    {
        for (const auto& [key, value] : entry.members())
            if (key != "substrate" && key != "carbon_atoms")
                throw std::invalid_argument("Unknown carbon_entry species setting " + key + " for " + cell.name);
        const auto name = entry.require("substrate").as_string();
        const auto substrate = metabolic_substrate(field, name, cell.name);
        if (!cell.phenotype.metabolic_uptake.contains(substrate))
            throw std::invalid_argument("Carbon entry requires uptake of " + std::string(name) + " for " + cell.name);
        if (std::none_of(cell.phenotype.membrane.begin(), cell.phenotype.membrane.end(),
                         [&](const auto& exchange) { return exchange.substrate == substrate; }))
            throw std::invalid_argument("Carbon entry requires membrane exchange for " + std::string(name) +
                                        " for " + cell.name);
        const auto carbon_atoms = entry.require("carbon_atoms").as_int();
        if (carbon_atoms <= 0)
            throw std::invalid_argument("Carbon entry carbon_atoms must be a positive integer for " + cell.name);
        if (atoms.contains(substrate))
            throw std::invalid_argument("Specify carbon entry species only once per substrate for " + cell.name);
        atoms[substrate] = carbon_atoms;
        result.species.push_back({substrate, carbon_atoms});
    }
    if (result.species.empty())
        throw std::invalid_argument("Carbon entry requires at least one species for " + cell.name);
    std::set<std::string> reaction_names;
    for (const auto entry : node.require("reactions").items())
    {
        for (const auto& [key, value] : entry.members())
            if (key != "name" && key != "inputs" && key != "outputs" && key != "requested_rate")
                throw std::invalid_argument("Unknown carbon_entry reaction setting " + key + " for " + cell.name);
        const std::string name = entry.require("name").as_string();
        if (name.empty())
            throw std::invalid_argument("Carbon entry reaction name is required for " + cell.name);
        if (!reaction_names.insert(name).second)
            throw std::invalid_argument("Duplicate carbon entry reaction " + name + " for " + cell.name);
        const auto read_terms = [&](const std::string& label) {
            const auto items = entry.require(label).items();
            if (items.empty())
                throw std::invalid_argument("Carbon entry reaction " + name + " requires nonempty " + label +
                                            " for " + cell.name);
            std::vector<Carbon_Entry_Term> terms;
            std::set<unsigned int> seen;
            for (const auto term : items)
            {
                for (const auto& [key, value] : term.members())
                    if (key != "substrate" && key != "coefficient")
                        throw std::invalid_argument("Unknown carbon_entry " + label + " setting " + key +
                                                    " for " + cell.name);
                const auto species_name = term.require("substrate").as_string();
                const auto substrate = metabolic_substrate(field, species_name, cell.name);
                if (!atoms.contains(substrate))
                    throw std::invalid_argument("Carbon entry reaction " + name + " references unknown species " +
                                                species_name + " for " + cell.name);
                if (!seen.insert(substrate).second)
                    throw std::invalid_argument("Carbon entry reaction " + name + " " + label +
                                                " requires unique substrates for " + cell.name);
                const auto coefficient = term.require("coefficient").as_double();
                if (!std::isfinite(coefficient) || !(coefficient > 0) || coefficient > BioFVM::largest_real ||
                    !std::isnormal(BioFVM::real(coefficient)))
                    throw std::invalid_argument("Carbon entry coefficient must be finite and positive for " + cell.name);
                terms.push_back({substrate, coefficient});
            }
            return terms;
        };
        auto inputs = read_terms("inputs");
        auto outputs = read_terms("outputs");
        for (const auto& input : inputs)
            if (std::any_of(outputs.begin(), outputs.end(),
                            [&](const auto& output) { return output.substrate == input.substrate; }))
                throw std::invalid_argument("Carbon entry reaction " + name +
                                            " cannot have the same species as input and output for " + cell.name);
        double carbon_in = 0, carbon_out = 0;
        for (const auto& input : inputs)
            carbon_in += atoms[input.substrate] * input.coefficient;
        for (const auto& output : outputs)
            carbon_out += atoms[output.substrate] * output.coefficient;
        if (std::abs(carbon_in - carbon_out) > 1e-9 * std::max({1.0, carbon_in, carbon_out}))
            throw std::invalid_argument("Carbon entry reaction " + name + " does not conserve carbon for " + cell.name);
        const auto requested = entry.require("requested_rate").as_double();
        if (!std::isfinite(requested) || requested < 0 || requested > BioFVM::largest_real ||
            (requested != 0 && !std::isnormal(BioFVM::real(requested))))
            throw std::invalid_argument("Carbon entry requested_rate must be finite and nonnegative for " + cell.name);
        result.reactions.push_back({name, std::move(inputs), std::move(outputs), requested});
    }
    if (result.reactions.empty())
        throw std::invalid_argument("Carbon entry requires at least one reaction for " + cell.name);
    return result;
}

void configure_metabolism(Cell_Definition& cell, Config_Node metabolism, const BioFVM::Microenvironment& field)
{
    auto& uptake = cell.phenotype.metabolic_uptake;
    if (metabolism)
    {
        const auto entries = metabolism.require("uptake").items();
        const auto membrane = metabolism.get("membrane");
        const auto glycolysis = metabolism.get("glycolysis");
        const auto conversions = metabolism.get("conversions");
        const auto atp = metabolism.get("atp");
        const auto biosynthesis = metabolism.get("biosynthesis");
        const auto oxidation = metabolism.get("oxidation");
        const auto carbon_entry = metabolism.get("carbon_entry");
        const auto share = metabolism.get("share_voxel_response");
        const auto support = metabolism.get("support_footprint");
        for (const auto& [key, value] : metabolism.members())
            if (key != "uptake" && key != "membrane" && key != "glycolysis" && key != "conversions" &&
                key != "atp" && key != "biosynthesis" && key != "oxidation" && key != "carbon_entry" &&
                key != "share_voxel_response" && key != "support_footprint")
                throw std::invalid_argument("Unknown metabolism setting for " + cell.name);
        uptake.clear();
        cell.phenotype.membrane.clear();
        cell.phenotype.glycolysis.reset();
        cell.phenotype.conversions.clear();
        cell.phenotype.atp.reset();
        cell.phenotype.biosynthesis.reset();
        cell.phenotype.oxidation.reset();
        cell.phenotype.carbon_entry.reset();
        cell.phenotype.share_voxel_response = share.as_bool();
        cell.phenotype.support_footprint = support.as_bool(false);
        for (const auto entry : entries)
        {
            const std::string name = entry.require("substrate").as_string();
            const auto substrate = metabolic_substrate(field, name, cell.name);
            const auto maximum = entry.require("max_rate").as_double();
            const auto half = entry.require("half_saturation").as_double();
            for (const auto& [key, value] : entry.members())
                if (key != "substrate" && key != "max_rate" && key != "half_saturation" &&
                    key != "hypoxic_uptake_factor")
                    throw std::invalid_argument("Unknown uptake setting for " + cell.name + " and " + name);
            const auto factor = entry.get("hypoxic_uptake_factor").as_double(1);
            if (maximum <= 0 || half <= 0)
                throw std::invalid_argument("Metabolic max_rate and half_saturation must be positive for " +
                                            cell.name + " and " + name);
            if (!(factor > 0) || factor > BioFVM::largest_real || !std::isnormal(BioFVM::real(factor)))
                throw std::invalid_argument("hypoxic_uptake_factor must be positive for " +
                                            cell.name + " and " + name);
            if (!uptake.emplace(substrate, Michaelis_Menten{maximum, half, factor}).second)
                throw std::invalid_argument("Duplicate metabolic uptake of " + name + " for " + cell.name);
        }
        if (membrane)
        {
            for (const auto entry : membrane.items())
            {
                const auto exchange = read_membrane(cell, entry, field);
                if (std::any_of(cell.phenotype.membrane.begin(), cell.phenotype.membrane.end(),
                                [&](const auto& existing) { return existing.substrate == exchange.substrate; }))
                    throw std::invalid_argument("Specify membrane exchange only once per substrate for " + cell.name);
                cell.phenotype.membrane.push_back(exchange);
            }
        }
        if (glycolysis)
            cell.phenotype.glycolysis = read_glycolysis(cell, glycolysis, field);
        if (conversions)
        {
            for (const auto entry : conversions.items())
            {
                const auto conversion = read_conversion(cell, entry, field);
                const bool duplicate =
                    (cell.phenotype.glycolysis &&
                     (cell.phenotype.glycolysis->lactate == conversion.product ||
                      (cell.phenotype.glycolysis->has_acid && cell.phenotype.glycolysis->acid == conversion.product))) ||
                    std::any_of(cell.phenotype.conversions.begin(), cell.phenotype.conversions.end(),
                                [&](const auto& pathway) { return pathway.product == conversion.product; });
                if (duplicate)
                    throw std::invalid_argument("Specify metabolic release only once per product and cell type for " +
                                                cell.name);
                cell.phenotype.conversions.push_back(conversion);
            }
        }
        if (atp)
            cell.phenotype.atp = read_atp(cell, atp, field);
        if (biosynthesis)
            cell.phenotype.biosynthesis = read_biosynthesis(cell, biosynthesis, field);
        if (oxidation)
            cell.phenotype.oxidation = read_oxidation(cell, oxidation, field);
        if (carbon_entry)
            cell.phenotype.carbon_entry = read_carbon_entry(cell, carbon_entry, field);
    }
    for (const auto& [substrate, rate] : uptake)
        if (cell.phenotype.secretion.uptake_rates[substrate] != 0)
            throw std::invalid_argument("Cannot combine metabolic uptake and uptake_rate for " +
                                        cell.name + " and " + field.density_names[substrate]);
}
}
