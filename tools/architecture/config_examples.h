#pragma once
#include "config_schema.h"
#include "config_source.h"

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

inline string selector_field(const Schema& schema, const string& table, std::string_view token)
{
    if (!one(table, {"Signal", "Behavior"}))
        return {};
    for (const auto* field : {"substrate", "cell", "custom", "phase"})
    {
        auto names = schema.attribute(table + "." + field, "selector_targets");
        if (names.size() > 1)
        {
            names.front() = ',';
            names.back() = ',';
            if (names.find("," + string(token) + ",") != string::npos)
                return field;
        }
    }
    return {};
}


inline bool legacy_config_field(const string& table, const string& key)
{
    if (table == "Domain" &&
        one(key, {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "dx", "dy", "dz", "use_2D"}))
        return true;
    if (table == "Options" &&
        one(key, {"random_seed", "legacy_random_points_on_sphere_in_divide", "disable_automated_spring_adhesions"}))
        return true;
    if ((table == "Save" && key == "SVG") || (table == "FullData" && key == "enable"))
        return true;
    return one(key, {"microenvironment_setup", "cell_definitions", "cell_rules", "initial_conditions",
                     "cell_insertions", "user_parameters", "phenotype", "physical_parameter_set",
                     "Dirichlet_options", "Dirichlet_boundary_condition", "parent_type",
                     "legacy_cell_defaults_copy", "cell_positions", "cell_interactions",
                     "cell_transformations", "phase_transition_rates", "phase_durations",
                     "initial_parameter_distributions", "standard_asymmetric_division"});
}

class ExampleConfig
{
    struct Reference
    {
        string space;
        string value;
        int line;
    };
    Report& report;
    const string path;
    const Schema& schema;
    AuthoredYaml yaml;
    std::map<string, Names> declarations;
    std::vector<Reference> references;
    std::set<const yaml_node_t*> active;

    static string unquote(const string& value)
    {
        if (value.size() > 1 && value.front() == '"' && value.back() == '"')
            return value.substr(1, value.size() - 2);
        return {};
    }

    bool unique(Names& keys, AuthoredNode node)
    {
        auto key = string(node.scalar());
        if (keys.insert(key).second)
            return true;
        report.add(path, node.line(), "PC709", "Duplicate mapping key \"" + key + "\".",
                   "Supply one value for this key.");
        return false;
    }

    void identifier(AuthoredNode node, const string& identity, const string& reference)
    {
        if (identity.empty() && reference.empty())
            return;
        const auto value = string(node.scalar());
        if (!canonical_field(value))
        {
            report.add(path, node.line(), "PC709", "Invalid model identifier \"" + value + "\".",
                       "Use lowercase snake_case and update references. Use label for presentation.");
            return;
        }
        if (one(identity, {"cells", "cell_profiles", "substrates"}) && !declarations[identity].insert(value).second)
            report.add(path, node.line(), "PC709", "Repeated " + identity + " identifier \"" + value + "\".",
                       "Choose a distinct name for each declaration.");
        if (one(reference, {"cells", "cell_profiles", "substrates"}))
            references.push_back({reference, value, node.line()});
    }

    void visit_value(const ConfigField& property, AuthoredNode value)
    {
        const auto attr = [&](const string& key) { return unquote(schema.attribute(property.qualified, key)); };
        if (property.type == "string")
            identifier(value, attr("identifier"), attr("reference"));
        else if (property.type == "[string]")
            yaml.items(value, [&](AuthoredNode item) { identifier(item, attr("identifier"), attr("reference")); });
        else if (property.type.starts_with('['))
        {
            if (!value.node || !active.insert(value.node).second)
                return;
            const auto record = property.type.substr(1, property.type.size() - 2);
            const auto key = attr("map_key");
            if (key.empty())
                yaml.items(value, [&](AuthoredNode item) { visit_record(record, item); });
            else
            {
                const auto key_field = record + "." + key;
                const auto key_role = [&](const string& role) {
                    auto parent = attr(role);
                    return parent.empty() ? unquote(schema.attribute(key_field, role)) : parent;
                };
                Names keys;
                yaml.pairs(value, [&](AuthoredNode name, AuthoredNode child) {
                    if (!unique(keys, name))
                        return;
                    if (property.qualified == "Model.parameters" &&
                        one(string(name.scalar()), {"number_of_cells", "random_seed"}))
                        report.add(path, name.line(), "PC710", "Obsolete " + string(name.scalar()) + " parameter.",
                                   "Use initial.random_per_type or options.seed.");
                    identifier(name, key_role("identifier"), key_role("reference"));
                    auto projected = attr("map_value");
                    if (projected.empty())
                        visit_record(record, child);
                    else if (auto target = config_field(schema, record, projected))
                        visit_value(*target, child);
                });
            }
            active.erase(value.node);
        }
        else
            visit_record(property.type, value);
    }

    void visit_record(const string& table, AuthoredNode node)
    {
        if (!node.node || !schema.wire.contains(table) || one(table, {"YamlValue", "NumberMap"}) ||
            !active.insert(node.node).second)
            return;
        Names keys;
        AuthoredNode code;
        yaml.pairs(node, [&](AuthoredNode name, AuthoredNode child) {
            auto key = string(name.scalar());
            if (!unique(keys, name))
                return;
            if (legacy_config_field(table, key))
                report.add(path, name.line(), "PC710", "Legacy configuration property " + key + ".",
                           "Move the value to the corresponding current model field.");
            if (key == "code")
                code = name;
            const auto target = selector_field(schema, table, key);
            if (auto property = config_field(schema, table, target.empty() ? key : target))
                visit_value(*property, child);
        });
        if (code.node && keys.contains("model"))
            report.add(path, code.line(), "PC710", "A numeric code accompanies a named model.",
                       "Select the model by its canonical name.");
        active.erase(node.node);
    }

public:
    ExampleConfig(Report& report, const string& path, const Schema& schema, std::string_view source)
        : report(report), path(path), schema(schema), yaml(report, path, source) {}

    void check()
    {
        visit_record("Model", yaml.root());
        for (const auto& [space, value, line] : references)
            if (!declarations[space].contains(value))
                report.add(path, line, "PC709", "Unknown " + space + " identifier \"" + value + "\".",
                           "Use a declared identifier from " + space + ".");
    }
};

inline void check_config_examples(Report& report, const Schema& schema)
{
    for (const auto& directory : fs::directory_iterator("examples"))
    {
        auto path = directory.path() / "model.yaml";
        if (fs::is_regular_file(path))
            ExampleConfig(report, path.generic_string(), schema, read(path)).check();
    }
    if (fs::is_directory("tests/fixtures/schema"))
        for (const auto& entry : fs::directory_iterator("tests/fixtures/schema"))
            if (entry.is_regular_file() && entry.path().extension() == ".yaml")
                ExampleConfig(report, entry.path().generic_string(), schema, read(entry.path())).check();
}
} // namespace audit
