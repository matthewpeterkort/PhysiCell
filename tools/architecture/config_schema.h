#pragma once
#include "schema.h"

namespace audit
{
struct ConfigField
{
    string qualified;
    string type;
};

inline std::optional<ConfigField> config_field(const Schema& schema, const string& table, std::string_view key, Names visited = {})
{
    if (!schema.wire.contains(table) || !visited.insert(table).second)
        return {};
    for (const auto& slot : schema.wire.at(table))
    {
        if (slot.ends_with(":deprecated"))
            continue;
        const auto colon = slot.find(':');
        const auto name = slot.substr(0, colon);
        const auto type = slot.substr(colon + 1, slot.find(':', colon + 1) - colon - 1);
        const auto qualified = table + "." + name;
        if (!schema.attribute(qualified, "inline_fields").empty())
        {
            if (auto nested = config_field(schema, type, key, visited))
                return nested;
        }
        else if (key == name)
            return ConfigField{qualified, type};
    }
    return {};
}

inline bool canonical_field(std::string_view name)
{
    const auto lowercase = [](char c) { return 'a' <= c && c <= 'z'; };
    if (name.empty() || !lowercase(name.front()))
        return false;
    bool separator = false;
    for (char c : name)
    {
        if (lowercase(c) || ('0' <= c && c <= '9'))
            separator = false;
        else if (c == '_' && !separator)
            separator = true;
        else
            return false;
    }
    return !separator;
}

inline void check_config_field_names(Report& report, const Schema& schema)
{
    const auto diagnose = [&](const string& field, const string& reason, const string& correction) {
        const auto& [path, line] = schema.locations.at(field);
        report.add(path, line, "PC705", field + " " + reason, correction);
    };
    for (const auto& [table, slots] : schema.wire)
        for (const auto& slot : slots)
        {
            if (slot.ends_with(":deprecated"))
                continue;
            const auto key = slot.substr(0, slot.find(':'));
            if (!canonical_field(key))
                diagnose(table + "." + key, "is not a canonical schema field.",
                         "Use lowercase snake_case and retain physical units in units metadata.");
        }

    for (const auto& [table, slots] : schema.wire)
    {
        Names public_keys;
        Names visiting;
        const auto collect = [&](const auto& self, const string& record) -> void {
            if (!schema.wire.contains(record) || !visiting.insert(record).second)
                return;
            for (const auto& slot : schema.wire.at(record))
            {
                if (slot.ends_with(":deprecated"))
                    continue;
                const auto colon = slot.find(':');
                const auto key = slot.substr(0, colon);
                const auto field = record + "." + key;
                if (!schema.attribute(field, "inline_fields").empty())
                    self(self, slot.substr(colon + 1, slot.find(':', colon + 1) - colon - 1));
                else if (!public_keys.insert(key).second)
                    diagnose(field, "collides with another public key in " + table + ".",
                             "Rename one field so every flattened key is unique.");
            }
            visiting.erase(record);
        };
        collect(collect, table);
    }
}

inline void check_config_numeric_types(Report& report, const Schema& schema)
{
    for (const auto& [table, slots] : schema.wire)
        for (const auto& slot : slots)
        {
            const auto colon = slot.find(':');
            const auto type = slot.substr(colon + 1, slot.find(':', colon + 1) - colon - 1);
            if (!one(type, {"string", "[string]"}) || slot.ends_with(":deprecated"))
                continue;
            const auto key = slot.substr(0, colon);
            const auto field = table + "." + key;
            const auto attribute = [&](const string& name) { return schema.attribute(field, name); };
            const auto role = attribute("text_role");
            const bool textual = !attribute("identifier").empty() || !attribute("reference").empty() ||
                !attribute("allowed").empty() ||
                one(role, {R"("label")", R"("units")", R"("path")", R"("csv")", R"("protocol")",
                           R"("format")", R"("metadata")", R"("user_text")", R"("observation_selector")",
                           R"("native_name")", R"("description")"});
            bool numerical = one(field, {"CustomDatum.value", "Options.seed", "BasalTraction.initial_pn",
                                         "Parameter.number", "NamedValue.value"});
            const auto lower = [&] {
                string result = key;
                for (auto& c : result)
                    if ('A' <= c && c <= 'Z')
                        c += 'a' - 'A';
                return result;
            }();
            for (auto suffix : {"_um", "_um2", "_um3", "_min", "_fmol", "_mm", "_pn", "_kpa"})
                numerical |= lower.ends_with(suffix);
            std::istringstream terms(lower);
            for (string term; std::getline(terms, term, '_');)
                numerical |= one(term, {"rate", "duration", "count", "seed", "probability", "coefficient",
                                        "fraction", "threshold", "concentration", "volume", "spacing", "mass",
                                        "amount"});
            const bool observation_column = role == R"("observation_selector")" && lower.ends_with("_column");
            if ((numerical && !observation_column) || !textual)
            {
                const auto& [path, line] = schema.locations.at(field);
                report.add(path, line, "PC706", field + (numerical ? " encodes a numerical quantity as text."
                                                                   : " has no declared textual purpose."),
                           numerical ? "Use an optional numeric scalar or numeric vector."
                                     : "Declare identifier, reference, allowed values or a recognized text_role.");
            }
        }
}

inline void check_config_wrappers(Report& report, const Schema& schema)
{
    const auto diagnose = [&](const string& name, const string& reason, const string& correction) {
        const auto& [path, line] = schema.locations.at(name);
        report.add(path, line, "PC707", name + " " + reason, correction);
    };
    std::map<string, Words> uses;
    for (const auto& [table, slots] : schema.wire)
    {
        if (one(table, {"Phenotype", "Physical", "Microenvironment", "MechanicsOptions", "MotilityOptions",
                        "CellTransformations", "InitialConditions", "CellPositions", "ParameterDistributions"}))
            diagnose(table, "is a legacy configuration wrapper.", "Move its controls to the owning record.");
        for (const auto& slot : slots)
        {
            if (slot.ends_with(":deprecated"))
                continue;
            const auto colon = slot.find(':');
            const auto key = slot.substr(0, colon);
            const auto field = table + "." + key;
            auto type = slot.substr(colon + 1, slot.find(':', colon + 1) - colon - 1);
            if (type.starts_with('['))
                type = type.substr(1, type.size() - 2);
            if (schema.wire.contains(type))
                uses[type].push_back(field);
            if ((key == "options" && table != "Model") ||
                one(key, {"phenotype", "physical_parameter_set", "microenvironment_setup", "cell_definitions",
                          "initial_conditions", "cell_positions", "cell_interactions", "cell_transformations",
                          "initial_parameter_distributions", "standard_asymmetric_division",
                          "phase_transition_rates", "phase_durations"}))
                diagnose(field, "restores an administrative configuration layer.",
                         "Place the controls directly on " + table + ".");
        }
    }
    for (const auto& [table, parents] : uses)
    {
        const auto& slots = schema.wire.at(table);
        if (parents.size() != 1 || slots.size() != 1 || table == "NumberMap")
            continue;
        const auto& slot = slots.front();
        const auto colon = slot.find(':');
        const auto field = table + "." + slot.substr(0, colon);
        if (slot[colon + 1] == '[' && !schema.attributes.contains(field) &&
            schema.attribute(parents.front(), "inline_fields").empty() &&
            schema.attribute(parents.front(), "map_key").empty())
            diagnose(table, "wraps a collection without declaring its own contract.",
                     "Put the collection on the owning record or declare the wrapper's validation or policy.");
    }
}

inline void check_named_collections(Report& report, const Schema& schema)
{
    const auto diagnose = [&](const string& field, const string& reason, const string& correction) {
        const auto& [path, line] = schema.locations.at(field);
        report.add(path, line, "PC708", field + " " + reason, correction);
    };
    const auto name = [](const string& slot) { return slot.substr(0, slot.find(':')); };
    const auto kind = [](const string& slot) {
        const auto start = slot.find(':') + 1;
        return slot.substr(start, slot.find(':', start) - start);
    };
    const auto unquote = [](const string& value) {
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
            return value.substr(1, value.size() - 2);
        return string{};
    };
    Names namespaces;
    for (const auto& [field, attrs] : schema.attributes)
        if (attrs.contains("identifier"))
            namespaces.insert(attrs.at("identifier"));
    for (const auto& [table, slots] : schema.wire)
    {
        // These implementation records already have a dedicated mapping adapter.
        if (one(table, {"YamlValue", "NumberMap"}))
            continue;
        for (const auto& slot : slots)
        {
            if (slot.ends_with(":deprecated"))
                continue;
            const auto field = table + "." + name(slot);
            const auto type = kind(slot);
            const auto attr = [&](const string& key) { return schema.attribute(field, key); };
            const auto map_key = attr("map_key");
            const auto map_value = attr("map_value");
            const auto role = attr("sequence_role");
            const auto element = type.starts_with('[') ? type.substr(1, type.size() - 2) : string{};
            const auto reference = attr("reference");
            if (!reference.empty() && !namespaces.contains(reference))
                diagnose(field, "references an undeclared namespace.", "Use a namespace declared with identifier.");
            if (!role.empty() && (element.empty() ||
                !one(role, {R"("ordered_program")", R"("ordered_events")", R"("repeated_updates")",
                            R"("ordered_groups")", R"("measurements")", R"("multi_target")"})))
                diagnose(field, "has an invalid sequence_role.", "Declare a recognized role on a vector.");
            if (table == "CellTraits" && attr("profile_block").empty())
                diagnose(field, "has no profile substitution contract.", "Declare profile_block for this trait.");
            const bool clearable = !attr("profile_block").empty() ||
                one(field, {"Mechanics.affinities", "DivisionProbabilities.probabilities",
                            "CellInteractions.attack", "CellInteractions.fusion",
                            "CellInteractions.live_phagocytosis", "AdvancedChemotaxis.sensitivities"});
            if (!element.empty() && clearable && !has(slot, ":preserve_empty"))
                diagnose(field, "loses an explicit empty configuration.", "Declare preserve_empty to allow clearing.");
            if (map_key.empty() && !map_value.empty())
                diagnose(field, "projects a value without a key.", "Declare map_key alongside map_value.");
            if (!schema.wire.contains(element))
            {
                if (!map_key.empty())
                    diagnose(field, "uses a mapping without an entry record.", "Use map_key on a vector of tables.");
                continue;
            }
            const auto& members = schema.wire.at(element);
            std::map<string, string> types;
            for (const auto& member : members)
                if (!member.ends_with(":deprecated"))
                    types.emplace(name(member), kind(member));
            const bool named = (types.contains("name") && types.size() > 1) ||
                (types.contains("key") && types.contains("value")) ||
                (types.contains("substrate") &&
                 (types.contains("coefficient") || types.contains("rate") || types.contains("value")));
            if (map_key.empty())
            {
                if (named && role.empty())
                    diagnose(field, "exposes an unkeyed named collection.",
                             "Declare map_key or a sequence_role that explains the ordering contract.");
                continue;
            }
            const auto key = unquote(map_key);
            if (!types.contains(key) || types.at(key) != "string")
                diagnose(field, "uses a missing or non-string map key.", "Select an existing string member with map_key.");
            if (!map_value.empty())
            {
                const auto value = unquote(map_value);
                if (types.size() != 2 || value == key || !types.contains(value))
                    diagnose(field, "uses an invalid value projection.",
                             "Select the sole non-key member with map_value.");
            }
            if (!role.empty() && role != R"("repeated_updates")")
                diagnose(field, "combines a map with an incompatible sequence role.",
                         "Use repeated_updates for an ordered map that permits repeated keys.");
        }
    }
}
} // namespace audit
