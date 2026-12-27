#include "config_resolution.h"
#include "physicell_api/yaml_generated.h"

#include <unordered_map>
#include <unordered_set>

namespace PhysiCell {

namespace {

std::string target_value(const physicell_api::BehaviorT& row)
{
    const auto field = physicell_api::selector_target(row);
    const auto count = !row.substrate.empty() + !row.cell.empty() + !row.custom.empty();
    if (row.phase)
    {
        if (field != "phase" || count || *row.phase < 0)
            throw std::invalid_argument("Invalid phase target for " + row.kind);
        return std::to_string(*row.phase);
    }
    if (field.empty() && count == 0)
        return {};
    if (count == 1)
    {
        if (field == "substrate" && !row.substrate.empty()) return row.substrate;
        if (field == "cell" && !row.cell.empty()) return row.cell;
        if (field == "custom" && !row.custom.empty()) return row.custom;
    }
    throw std::invalid_argument("Invalid rule selector target for " + row.kind);
}

void expand_cell_name_scopes(physicell_api::ModelT& model)
{
    // Lower inherited local programs in the receiving cell's namespace.
    using Traits = physicell_api::CellTraitsT;
    struct Authored_Cell
    {
        const Traits* traits;
        std::optional<double> total;
        std::optional<double> nuclear;
    };
    std::unordered_map<std::string_view, Authored_Cell> earlier;
    for (auto& cell : model.cells)
    {
        if (!cell->traits)
            cell->traits = std::make_unique<Traits>();
        auto& traits = *cell->traits;
        if (const auto* profile = cell_profile(model, *cell))
        {
            physicell_api::substitute_profile(traits, *profile);
            cell->profile.clear();
            cell->profile_present = false;
        }
        auto total = traits.volume ? traits.volume->total : std::nullopt;
        auto nuclear = traits.volume ? traits.volume->nuclear : std::nullopt;
        if (cell->has_parent())
        {
            const auto parent = earlier.find(cell->parent);
            if (parent == earlier.end())
                throw std::invalid_argument("cells." + cell->name + ".parent must name an earlier cell definition");
            const auto& inherited = parent->second;
            if (!total) total = inherited.total;
            if (!nuclear) nuclear = inherited.nuclear;
            const auto inherit_block = [](auto& local, const auto& source) {
                if (!local && source)
                    local = std::make_unique<std::remove_cvref_t<decltype(*source)>>(*source);
            };
            if (!traits.intracellular_chemistry && inherited.traits->intracellular_chemistry)
            {
                inherit_block(traits.intracellular_chemistry, inherited.traits->intracellular_chemistry);
                if (std::ranges::any_of(traits.intracellular_chemistry->species, [](const auto& species) {
                    return species->compartment == "nucleus" || species->compartment == "cytoplasm";
                }))
                {
                    if (!traits.volume)
                        traits.volume = std::make_unique<physicell_api::CellVolumeT>();
                    traits.volume->total = total;
                    traits.volume->nuclear = nuclear;
                }
            }
            inherit_block(traits.protein_synthesis, inherited.traits->protein_synthesis);
            inherit_block(traits.metabolism, inherited.traits->metabolism);
        }
        earlier.emplace(cell->name, Authored_Cell{&traits, total, nuclear});
    }
}

}

std::string native_selector(const physicell_api::BehaviorT& row)
{
    static const std::unordered_map<std::string, std::string> names{
        {"secretion", "@ secretion"}, {"secretion_target", "@ secretion target"}, {"uptake", "@ uptake"},
        {"export_rate", "@ export"}, {"chemotaxis", "chemotactic sensitivity to @"},
        {"attack", "attack @"}, {"transformation", "transform to @"},
        {"adhesion_affinity", "adhesive affinity to @"}, {"live_phagocytosis", "phagocytose @"},
        {"fusion", "fuse to @"}, {"asymmetric_division", "asymmetric division to @"},
        {"immunogenicity", "immunogenicity to @"}, {"custom", "custom:@"},
        {"cycle_exit", "exit from cycle phase @"}, {"cycle_entry", "cycle entry"},
        {"apoptosis", "apoptosis"}, {"necrosis", "necrosis"},
        {"migration_speed", "migration speed"}, {"migration_bias", "migration bias"},
        {"persistence_time", "migration persistence time"}, {"movable", "is_movable"},
        {"damage_rate", "damage rate"}, {"damage_repair_rate", "damage repair rate"},
        {"adhesion", "cell-cell adhesion"}, {"spring_elasticity", "cell-cell adhesion elastic constant"},
        {"adhesion_distance", "relative maximum adhesion distance"}, {"repulsion", "cell-cell repulsion"},
        {"basement_adhesion", "cell-BM adhesion"}, {"basement_repulsion", "cell-BM repulsion"},
        {"apoptotic_phagocytosis", "phagocytose apoptotic cell"}, {"necrotic_phagocytosis", "phagocytose necrotic cell"},
        {"other_dead_phagocytosis", "phagocytose other dead cell"},
        {"attachment_rate", "cell attachment rate"}, {"detachment_rate", "cell detachment rate"},
        {"max_attachments", "maximum number of cell attachments"},
        {"volume", "volume"}, {"attack_damage", "attack damage rate"}, {"attack_duration", "attack duration"},
    };
    auto found = names.find(row.kind);
    if (found == names.end())
        throw std::invalid_argument("Unknown rule behavior selector " + row.kind);
    auto label = found->second;
    const auto target = target_value(row);
    if (const auto marker = label.find('@'); marker != label.npos)
        label.replace(marker, 1, target);
    return label;
}

void lower_native_names(physicell_api::ModelT& model)
{
    if (!model.native_names)
        return;

    using Names = std::unordered_map<std::string, std::string>;
    const auto names = [](Names resolved, const auto& authored) {
        for (const auto& entry : authored)
        {
            const auto& value = entry->value;
            if (!resolved.contains(entry->key) || value.empty() ||
                value.find_first_of(",\r\n\t") != std::string::npos)
                throw std::invalid_argument("Invalid native name mapping for " + entry->key);
            resolved.at(entry->key) = value;
        }
        std::unordered_set<std::string_view> used;
        for (const auto& [key, value] : resolved)
            if (!used.insert(value).second)
                throw std::invalid_argument("Duplicate native name " + value);
        return resolved;
    };

    const auto identities = [](const auto& declarations) {
        Names result;
        for (const auto& row : declarations)
            result.emplace(row->name, row->name);
        return result;
    };

    Names custom_ids;
    const auto record_custom = [&](const auto& declarations) {
        for (const auto& row : declarations)
            if (row->traits)
                for (const auto& data : row->traits->custom_data)
                    custom_ids.emplace(data->key, data->key);
    };
    record_custom(model.cells);
    record_custom(model.cell_profiles);
    const auto cells = names(identities(model.cells), model.native_names->cells);
    const auto substrates = names(identities(model.substrates), model.native_names->substrates);
    const auto custom = names(std::move(custom_ids), model.native_names->custom_data);
    struct Scoped_Names
    {
        Names aliases;
        std::unordered_set<std::string> declarations;
        std::unordered_set<std::string> external_names;
    };
    using Families = std::unordered_map<std::string_view, Scoped_Names>;
    const auto load = [](auto& scope, const auto& authored) {
        const auto add = [&](std::string_view family, const auto& entries) {
            auto& target = scope[family];
            for (const auto& entry : entries)
            {
                if (entry->value.empty() || entry->value.find_first_of(",\r\n\t") != std::string::npos)
                    throw std::invalid_argument("Invalid native name mapping for " + entry->key);
                target.aliases.emplace(entry->key, entry->value);
                target.external_names.insert(entry->value);
            }
        };
        add("species", authored.species);
        add("proteins", authored.proteins);
        add("reactions", authored.reactions);
        add("inventory", authored.inventory);
        add("chromatin", authored.chromatin);
        add("lesion_classes", authored.lesion_classes);
        add("repair_routes", authored.repair_routes);
        add("carriers", authored.carriers);
        if constexpr (requires { authored.extracellular_processes; })
            add("extracellular_processes", authored.extracellular_processes);
    };
    Families global;
    load(global, *model.native_names);
    std::unordered_map<std::string, Families> by_cell;
    for (const auto& entry : model.native_names->by_cell)
    {
        if (!cells.contains(entry->key) || !entry->value)
            throw std::invalid_argument("Unknown cell in native_names.by_cell: " + entry->key);
        load(by_cell[entry->key], *entry->value);
    }
    if (!by_cell.empty())
        expand_cell_name_scopes(model);

    auto translate = [&](std::string_view family, std::string& name, bool declaration, std::string_view cell) {
        if (name.empty())
            return;
        if (auto common = global.find(family); common != global.end())
        {
            if (declaration)
                common->second.declarations.insert(name);
            const auto local = by_cell.find(std::string(cell));
            bool externally_bound = common->second.external_names.contains(name);
            if (local != by_cell.end() && local->second.contains(family))
            {
                auto& scope = local->second.at(family);
                if (declaration)
                    scope.declarations.insert(name);
                if (const auto alias = scope.aliases.find(name); alias != scope.aliases.end())
                {
                    name = alias->second;
                    return;
                }
                externally_bound |= scope.external_names.contains(name);
            }
            if (const auto alias = common->second.aliases.find(name); alias != common->second.aliases.end())
                name = alias->second;
            else if (!declaration && externally_bound)
                throw std::invalid_argument("Expected a canonical " + std::string(family) + " reference, got " + name);
        }
        else
        {
            const auto& mapping = family == "cells" ? cells : family == "substrates" ? substrates : custom;
            const auto found = mapping.find(name);
            if (found == mapping.end())
                throw std::invalid_argument("Unknown " + std::string(family) + " reference " + name);
            name = found->second;
        }
    };
    physicell_api::lower_names(model, translate);
    const auto check = [](const Families& scope, const Families& defaults, const std::string& path) {
        for (const auto& [family, local] : scope)
        {
            for (const auto& [key, value] : local.aliases)
                if (!local.declarations.contains(key))
                    throw std::invalid_argument(path + "." + std::string(family) + " names an unknown declaration: " + key);
            std::unordered_set<std::string_view> effective;
            const auto& common = defaults.at(family).aliases;
            for (const auto& key : local.declarations)
            {
                const auto alias = local.aliases.find(key);
                const auto fallback = common.find(key);
                const auto& value = alias != local.aliases.end() ? alias->second :
                                    fallback != common.end() ? fallback->second : key;
                if (!effective.insert(value).second)
                    throw std::invalid_argument(path + "." + std::string(family) + " has duplicate native name " + value);
            }
        }
    };
    check(global, global, "native_names");
    for (const auto& [cell, local] : by_cell)
        check(local, global, "native_names.by_cell." + cell);
}

}
