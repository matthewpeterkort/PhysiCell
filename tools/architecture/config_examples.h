#pragma once
#include "config_compact.h"

namespace audit
{
inline bool configuration_number_or_bool(std::string_view type)
{
    return type == "bool" || type == "long" || type == "ulong" || type == "uint" || type == "double";
}

inline bool inline_configuration_vector(const Schema& schema, const ConfigField& field)
{
    return !schema.attribute(field.qualified, "coordinates").empty() ||
           one(schema.attribute(field.qualified, "length"), {"2", "3"}) ||
           one(field.qualified, {"CellLattice.counts", "CellLattice.origin_um", "CellLattice.spacing_um",
                                 "WellGeometry.center_um", "Positions.mesh_multipliers"});
}

inline bool matches_authoring_default(const Schema& schema, const ConfigField& field, const ConfigNode& value)
{
    const auto metadata = schema.attribute(field.qualified, "authoring_default");
    if (metadata.size() < 2 || metadata.front() != '"' || metadata.back() != '"')
        return false;
    const ConfigNode expected{ConfigNode::text, value.line, metadata.substr(1, metadata.size() - 2)};
    if (field.type == "bool")
        return expected.flag() && value.flag() == expected.flag();
    if (configuration_number_or_bool(field.type))
        return expected.numeric() && value.numeric() == expected.numeric();
    return field.type == "string" && value.str() == expected.str();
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
    bool check_style;
    std::map<string, Names> declarations;
    std::vector<Reference> references;
    std::set<const yaml_node_t*> active;
    std::set<const yaml_node_t*> inline_vectors;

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
        if (check_style)
        {
            const std::string_view type = property.type;
            const auto element = type.starts_with('[') ? type.substr(1, type.size() - 2) : type;
            const auto check_scalar = [&](AuthoredNode scalar) {
                if (scalar.node->type != YAML_SCALAR_NODE)
                    return;
                if (scalar.node->data.scalar.style != YAML_PLAIN_SCALAR_STYLE)
                    report.add(path, scalar.line(), "PC713", property.qualified + " uses text for a number or boolean.",
                               "Write the number or boolean without quotes.");
            };
            if (value.node && configuration_number_or_bool(element))
            {
                if (value.node->type == YAML_SEQUENCE_NODE)
                {
                    if (element != "bool" && inline_configuration_vector(schema, property))
                    {
                        inline_vectors.insert(value.node);
                        if (value.node->data.sequence.style != YAML_FLOW_SEQUENCE_STYLE ||
                            value.node->start_mark.line != value.node->end_mark.line)
                            report.add(path, value.line(), "PC713", property.qualified + " requires an inline numeric vector.",
                                       "Write the vector on one line, such as [-32, 0, 0].");
                    }
                    yaml.items(value, check_scalar);
                }
                else if (!type.starts_with('[') || !schema.attribute(property.qualified, "scalar_or_vector").empty())
                    check_scalar(value);
            }
            if (value.node && value.node->type == YAML_SCALAR_NODE &&
                matches_authoring_default(schema, property, {ConfigNode::text, value.line(), string(value.scalar())}))
                report.add(path, value.line(), "PC713", property.qualified + " repeats its declared default.",
                           "Omit the field to use its default.");
        }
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
        if (!node.node || !schema.wire.contains(table) || table == "YamlValue" ||
            !active.insert(node.node).second)
            return;
        const auto visit_projected = [&](const string& key, AuthoredNode value) {
            if (const auto field = config_field(schema, table, key))
                visit_value(*field, value);
        };
        if (table == "NumberMap")
        {
            if (const auto field = config_field(schema, "NumberEntry", "value"))
                yaml.pairs(node, [&](AuthoredNode, AuthoredNode value) { visit_value(*field, value); });
            active.erase(node.node);
            return;
        }
        if (table == "CustomDatum" && node.node->type == YAML_SCALAR_NODE)
            visit_projected("value", node);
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
            visit_projected(target.empty() ? key : target, child);
        });
        if (code.node && keys.contains("model"))
            report.add(path, code.line(), "PC710", "A numeric code accompanies a named model.",
                       "Select the model by its canonical name.");
        active.erase(node.node);
    }

    void check_collection_style()
    {
        yaml.nodes([&](AuthoredNode value) {
            const auto& node = *value.node;
            if (node.type == YAML_MAPPING_NODE && node.data.mapping.style == YAML_FLOW_MAPPING_STYLE &&
                node.data.mapping.pairs.start != node.data.mapping.pairs.top)
                report.add(path, value.line(), "PC713", "Use block YAML for mappings.",
                           "Put each mapping key on its own indented line. Use {} for an explicit empty mapping.");
            if (node.type == YAML_SEQUENCE_NODE && node.data.sequence.style == YAML_FLOW_SEQUENCE_STYLE &&
                node.data.sequence.items.start != node.data.sequence.items.top && !inline_vectors.contains(value.node))
                report.add(path, value.line(), "PC713", "Use block YAML for non-vector sequences.",
                           "Put each list item on its own indented line starting with a dash.");
        });
    }

public:
    ExampleConfig(Report& report, const string& path, const Schema& schema, std::string_view source,
                  bool authored_style = true)
        : report(report), path(path), schema(schema), yaml(report, path, source),
          check_style(authored_style && path.starts_with("examples/")) {}

    void check()
    {
        visit_record("Model", yaml.root());
        if (check_style)
            check_collection_style();
        if (path.starts_with("examples/"))
            CompactConfig(report, path, schema, authored_tree(yaml)).check();
        for (const auto& [space, value, line] : references)
            if (!declarations[space].contains(value))
                report.add(path, line, "PC709", "Unknown " + space + " identifier \"" + value + "\".",
                           "Use a declared identifier from " + space + ".");
    }
};

inline void check_config_examples(Report& report, const Schema& schema)
{
    for (const auto& entry : fs::recursive_directory_iterator("examples"))
    {
        const auto& path = entry.path();
        if (entry.is_regular_file() && one(path.extension().string(), {".yaml", ".yml"}))
            ExampleConfig(report, path.generic_string(), schema, read(path)).check();
    }
    if (fs::is_directory("tests/fixtures/schema"))
        for (const auto& entry : fs::directory_iterator("tests/fixtures/schema"))
            if (entry.is_regular_file() && entry.path().extension() == ".yaml")
                ExampleConfig(report, entry.path().generic_string(), schema, read(entry.path())).check();
}
} // namespace audit
