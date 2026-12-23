#include "extracellular_chemistry.h"
#include "io/input/yaml_config.h"
#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
namespace
{
using inventory = std::map<std::string, double>;

void check_keys(Config_Node row, std::initializer_list<std::string_view> keys)
{
    for (const auto& [key, _] : row.members())
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::invalid_argument("Unknown extracellular chemistry setting " + key);
}

double nonnegative(Config_Node row, const char* key)
{
    const auto value = row.require(key).as_double();
    if (value < 0 || !std::isfinite(value))
        throw std::invalid_argument(std::string("Invalid extracellular parameter ") + key);
    return value;
}

void add(inventory& sum, const inventory& components, double factor = 1)
{
    for (const auto& [tag, coefficient] : components) sum[tag] += coefficient * factor;
}

void conserve(const inventory& before, const inventory& after)
{
    if (before.size() == after.size() && std::all_of(before.begin(), before.end(), [&](const auto& entry) {
            const auto it = after.find(entry.first);
            return it != after.end() && std::abs(it->second - entry.second) <= 1e-12 * entry.second;
        })) return;
    throw std::invalid_argument("Extracellular reaction does not conserve the declared inventories");
}

void append_capacity(Config_Node row, const BioFVM::fluid_program& fluid,
                     std::size_t plane, BioFVM::extracellular_program& out)
{
    if (bool(row.get("capacity_fmol")) == bool(row.get("capacity_fmol_per_um2")))
        throw std::invalid_argument("Declare one adsorption capacity, total or per unit area");
    const auto total = row.get("capacity_fmol") ? nonnegative(row, "capacity_fmol") :
                       fluid.area_um2 * nonnegative(row, "capacity_fmol_per_um2");
    const auto weights = row.get("site_weights").items();
    if (row.get("site_weights") && weights.size() != plane)
        throw std::invalid_argument("One site weight required per well column");
    const auto offset = out.capacity.size();
    double sum{};
    for (std::size_t i = 0; i < plane; ++i)
    {
        const bool wet = !fluid.floor.wet_columns || fluid.column_fraction[i] > 0;
        const double value = weights.empty() ? double(wet) : weights[i].as_double();
        if (value < 0 || (!wet && value))
            throw std::invalid_argument("Adsorption sites must lie on wet plate area");
        out.capacity.push_back(value);
        sum += value;
    }
    if (!std::isfinite(sum) || !std::isfinite(total) || !(sum > 0))
        throw std::invalid_argument("Invalid adsorption site distribution");
    for (auto i = offset; i < out.capacity.size(); ++i)
        out.capacity[i] = total * (out.capacity[i] / sum);
    const auto fraction = nonnegative(row, "initial_occupancy");
    if (fraction > 1) throw std::invalid_argument("Adsorption occupancy must be in [0, 1]");
    out.initial_fraction.push_back(fraction);
}
}

void configure_extracellular_chemistry(Config_Node node, BioFVM::Microenvironment& field)
{
    if (!node) return;
    check_keys(node, {"substeps", "inventories", "binding", "adsorption", "conversions"});
    auto& fluid = field.options.fluid;
    auto& out = fluid.chemistry;
    const auto substeps = node.require("substeps").as_int();
    if (substeps <= 0) throw std::invalid_argument("Extracellular chemistry requires positive substeps");
    out.substeps = static_cast<unsigned int>(substeps);
    const auto plane = field.mesh.x_coordinates.size() * field.mesh.y_coordinates.size();
    std::vector<inventory> composition;
    std::map<std::string, unsigned int> species;
    for (const auto& [name, counts] : node.require("inventories").members())
    {
        const auto index = field.find_density_index(name);
        if (index < 0 || field.decay_rates[index] || !species.emplace(name, species.size()).second)
            throw std::invalid_argument("Expected distinct extracellular substrates with zero untracked decay");
        out.species.push_back({static_cast<unsigned int>(index), fluid.field_units_per_mM[index]});
        auto& tags = composition.emplace_back();
        for (const auto& [tag, value] : counts.members())
        {
            const auto n = value.as_double();
            if (tag.empty() || !(n > 0) || !tags.emplace(tag, n).second)
                throw std::invalid_argument("Invalid extracellular inventory for " + name);
        }
        if (tags.empty()) throw std::invalid_argument("Empty extracellular inventory for " + name);
    }
    const auto find = [&](const std::string& name) {
        const auto it = species.find(name);
        if (it == species.end()) throw std::invalid_argument("Missing extracellular inventory for " + name);
        return it->second;
    };
    std::set<std::string> names;
    const auto label = [&](Config_Node row) {
        std::string name = row.require("name").as_string();
        if (name.empty() || !names.insert(name).second)
            throw std::invalid_argument("Distinct extracellular reaction names required");
        return name;
    };
    for (const auto row : node.get("binding").items())
    {
        check_keys(row, {"name", "solute", "partner", "complex", "association_per_mM_min", "dissociation_per_min"});
        const auto a = find(row.require("solute").as_string());
        const auto b = find(row.require("partner").as_string());
        const auto c = find(row.require("complex").as_string());
        if (a == b || a == c || b == c)
            throw std::invalid_argument("Mobile binding requires three different species");
        auto components = composition[a];
        add(components, composition[b]);
        conserve(components, composition[c]);
        out.binding.push_back({a, b, c, nonnegative(row, "association_per_mM_min"), nonnegative(row, "dissociation_per_min")});
        out.channels.push_back(label(row));
    }
    for (const auto row : node.get("conversions").items())
    {
        check_keys(row, {"name", "reactant", "products", "rate_per_min"});
        const auto source = find(row.require("reactant").as_string());
        const auto start = out.products.size();
        inventory formed;
        for (const auto& [name, coefficient] : row.require("products").members())
        {
            const auto index = find(name);
            const auto yield = coefficient.as_double();
            if (!(yield > 0) || index == source)
                throw std::invalid_argument("Invalid extracellular conversion product");
            add(formed, composition[index], yield);
            out.products.push_back({index, yield});
        }
        if (!formed.empty()) conserve(composition[source], formed);
        out.conversions.push_back({source, start, out.products.size(), nonnegative(row, "rate_per_min")});
        out.channels.push_back(label(row));
    }
    for (const auto row : node.get("adsorption").items())
    {
        check_keys(row, {"name", "solute", "capacity_fmol", "capacity_fmol_per_um2", "site_weights",
                         "initial_occupancy", "association_per_mM_min", "dissociation_per_min", "loss_per_min"});
        append_capacity(row, fluid, plane, out);
        out.adsorption.push_back({find(row.require("solute").as_string()), nonnegative(row, "association_per_mM_min"),
                                  nonnegative(row, "dissociation_per_min"), nonnegative(row, "loss_per_min")});
        out.sites.push_back(label(row));
    }
    if (names.empty()) throw std::invalid_argument("Empty extracellular chemistry program");
}
}
