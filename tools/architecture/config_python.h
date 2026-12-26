#pragma once
#include "config_examples.h"
#include <charconv>

namespace audit
{
class PythonConfig
{
    Report& report;
    const string path;
    const Schema& schema;
    AuthoredYaml syntax;
    Names schema_modules;
    Names model_modules;
    std::map<string, string> constructors;
    std::map<string, AuthoredNode> constants;
    std::map<string, AuthoredNode> returns;

    struct ModelNames
    {
        std::map<string, Names> known;
        struct Reference { string family, name; int line; };
        std::vector<Reference> references;
    };
    std::optional<ModelNames> model_names;

    AuthoredNode get(AuthoredNode node, std::string_view key)
    {
        AuthoredNode result;
        syntax.pairs(node, [&](AuthoredNode name, AuthoredNode value) {
            if (name.scalar() == key)
                result = value;
        });
        return result;
    }

    string type(AuthoredNode node) { return string(get(node, "node").scalar()); }

    int line(AuthoredNode node)
    {
        int result = 1;
        const auto value = get(node, "line").scalar();
        if (!value.empty())
            std::from_chars(value.data(), value.data() + value.size(), result);
        return result;
    }

    AuthoredNode resolve(AuthoredNode node)
    {
        Names visited;
        for (;;)
        {
            if (type(node) == "Name")
            {
                const auto name = string(get(node, "id").scalar());
                if (!constants.contains(name) || !visited.insert(name).second)
                    return node;
                node = constants.at(name);
            }
            else if (type(node) == "Call" && type(get(node, "func")) == "Name")
            {
                const auto name = string(get(get(node, "func"), "id").scalar());
                std::size_t arguments = 0;
                syntax.items(get(node, "args"), [&](AuthoredNode) { ++arguments; });
                syntax.items(get(node, "keywords"), [&](AuthoredNode) { ++arguments; });
                if (arguments || !returns.contains(name) || !visited.insert(name).second)
                    return node;
                node = returns.at(name);
            }
            else
                return node;
        }
    }

    std::optional<string> literal(AuthoredNode node)
    {
        node = resolve(node);
        if (type(node) != "Constant" || get(node, "literal_kind").scalar() != "str")
            return {};
        return string(get(node, "value").scalar());
    }

    void read_import(AuthoredNode node, bool from)
    {
        const auto module = get(node, "module").scalar();
        syntax.items(get(node, "names"), [&](AuthoredNode imported) {
            const auto symbol = string(get(imported, "name").scalar());
            auto alias = string(get(imported, "asname").scalar());
            if (alias.empty() || alias == "null")
                alias = symbol;
            if (!from && symbol == "physicell_api")
                schema_modules.insert(alias);
            else if (!from && symbol == "physicell")
                model_modules.insert(alias);
            else if (from && module == "physicell_api")
                constructors.emplace(alias, symbol);
            else if (from && module == "physicell" && symbol == "Model")
                constructors.emplace(alias, "Model");
        });
    }

    string constructor(AuthoredNode node)
    {
        node = resolve(node);
        if (type(node) == "Name")
        {
            auto name = string(get(node, "id").scalar());
            if (constructors.contains(name) && !constants.contains(name))
                return constructors.at(name);
        }
        if (type(node) == "Attribute")
        {
            const auto base = get(node, "value");
            auto alias = string(get(base, "id").scalar());
            auto name = string(get(node, "attr").scalar());
            if (type(base) == "Name" && !constants.contains(alias) &&
                (schema_modules.contains(alias) || (name == "Model" && model_modules.contains(alias))))
                return name;
        }
        return {};
    }

    void check_identifier(const string& field, AuthoredNode value)
    {
        const auto reference = schema.attribute(field, "reference");
        if (schema.attribute(field, "identifier").empty() && reference.empty())
            return;
        if (auto name = literal(value))
        {
            if (!canonical_field(*name))
                report.add(path, line(value), "PC709", "Invalid model identifier \"" + *name + "\".",
                           "Use lowercase snake_case and update references. Use label for presentation.");
            else if (model_names && reference.size() > 2)
                model_names->references.push_back({reference.substr(1, reference.size() - 2), *name, line(value)});
        }
    }

    void dictionary(AuthoredNode node, auto inspect)
    {
        if (type(node) != "Dict")
            return;
        std::vector<AuthoredNode> keys;
        syntax.items(get(node, "keys"), [&](AuthoredNode key) { keys.push_back(key); });
        std::size_t index = 0;
        Names seen;
        syntax.items(get(node, "values"), [&](AuthoredNode value) {
            if (index >= keys.size())
                return;
            auto key = keys[index++];
            if (auto name = literal(key))
            {
                if (!seen.insert(*name).second)
                    report.add(path, line(key), "PC709", "Duplicate mapping key \"" + *name + "\".",
                               "Supply one value for this key.");
                else
                    inspect(*name, key, value);
            }
        });
    }

    void check_value(const ConfigField& property, AuthoredNode value)
    {
        value = resolve(value);
        if (property.type == "string")
            check_identifier(property.qualified, value);
        else if (property.type == "[string]")
            syntax.items(get(value, "elts"), [&](AuthoredNode item) { check_identifier(property.qualified, item); });
        else if (property.type.starts_with('['))
        {
            const auto child = property.type.substr(1, property.type.size() - 2);
            const auto map_key = schema.attribute(property.qualified, "map_key");
            if (!map_key.empty())
                dictionary(value, [&](const string& key, AuthoredNode name, AuthoredNode row) {
                    check_identifier(property.qualified, name);
                    check_identifier(child + "." + map_key.substr(1, map_key.size() - 2), name);
                    if (property.qualified == "Model.parameters" && one(key, {"number_of_cells", "random_seed"}))
                        report.add(path, line(name), "PC710", "Obsolete " + key + " parameter.",
                                   "Use initial.random_per_type or options.seed.");
                    const auto projection = schema.attribute(property.qualified, "map_value");
                    if (projection.empty())
                        record(child, row);
                    else if (auto projected = config_field(schema, child, projection.substr(1, projection.size() - 2)))
                        check_value(*projected, row);
                });
            else
                syntax.items(get(value, "elts"), [&](AuthoredNode item) { record(child, item); });
        }
        else
            record(property.type, value);
    }

    void check_field(const string& table, const string& key, AuthoredNode name, AuthoredNode value)
    {
        if (legacy_config_field(table, key))
            report.add(path, line(name), "PC710", "Legacy configuration property " + key + ".",
                       "Move the value to the corresponding current model field.");
        if (table == "Model" && key == "settings")
            record("Model", value);
        else
        {
            if (model_names && table == "Model" && one(key, {"cells", "cell_profiles", "substrates"}))
            {
                const auto map = resolve(value);
                if (type(map) == "Dict")
                {
                    Names declared;
                    bool complete = true;
                    syntax.items(get(map, "keys"), [&](AuthoredNode item) {
                        if (const auto id = literal(item))
                            declared.insert(*id);
                        else
                            complete = false;
                    });
                    if (complete)
                        model_names->known.insert_or_assign(key, std::move(declared));
                }
            }
            const auto target = selector_field(schema, table, key);
            if (auto property = config_field(schema, table, target.empty() ? key : target))
                check_value(*property, value);
        }
    }

    void record(const string& table, AuthoredNode node)
    {
        if (!schema.wire.contains(table) || one(table, {"YamlValue", "NumberMap"}))
            return;
        node = resolve(node);
        if (!active.insert(node.node).second)
            return;
        bool named = false;
        AuthoredNode code;
        dictionary(node, [&](const string& key, AuthoredNode name, AuthoredNode value) {
            named |= key == "model";
            if (key == "code")
                code = name;
            check_field(table, key, name, value);
        });
        if (code.node && named)
            report.add(path, line(code), "PC710", "A numeric code accompanies a named model.",
                       "Select the model by its canonical name.");
        active.erase(node.node);
    }

    void call(AuthoredNode node)
    {
        const auto table = constructor(get(node, "func"));
        if (table.empty())
            return;
        if (one(table, {"Phenotype", "Physical", "Microenvironment", "MechanicsOptions", "MotilityOptions",
                        "CellDefinition", "CellTransformations", "InitialConditions", "CellPositions",
                        "ParameterDistributions", "UserParameter", "UserParameterEntry"}))
            report.add(path, line(node), "PC710", "Legacy constructor " + table + ".",
                       "Use the generated configuration record for the current schema.");
        if (table == "Model")
            model_names.emplace();
        Names keys;
        AuthoredNode code;
        syntax.items(get(node, "keywords"), [&](AuthoredNode keyword) {
            auto key = string(get(keyword, "arg").scalar());
            keys.insert(key);
            if (key == "code")
                code = keyword;
            check_field(table, key, keyword, get(keyword, "value"));
        });
        if (code.node && keys.contains("model"))
            report.add(path, line(code), "PC710", "A numeric code accompanies a named model.",
                       "Select the model by its canonical name.");
        if (table == "Model")
        {
            for (const auto& [family, name, source_line] : model_names->references)
                if (const auto known = model_names->known.find(family);
                    known != model_names->known.end() && !known->second.contains(name))
                    report.add(path, source_line, "PC709", "Unknown " + family + " identifier \"" + name + "\".",
                               "Use a declared identifier from " + family + ".");
            model_names.reset();
        }
    }

    std::set<const yaml_node_t*> active;

    void walk(AuthoredNode node)
    {
        auto kind = type(node);
        if (kind == "Import" || kind == "ImportFrom")
            read_import(node, kind == "ImportFrom");
        if (kind == "Call")
            call(node);
        if (kind == "Assign")
            syntax.items(get(node, "targets"), [&](AuthoredNode target) {
                if (type(target) == "Name")
                    constants[string(get(target, "id").scalar())] = get(node, "value");
            });
        if (kind == "FunctionDef" || kind == "AsyncFunctionDef")
        {
            auto outer = constants;
            const auto body = get(node, "body");
            std::size_t statements = 0;
            AuthoredNode value;
            syntax.items(body, [&](AuthoredNode statement) {
                ++statements;
                if (type(statement) == "Return")
                    value = get(statement, "value");
            });
            if (statements == 1 && value.node && kind == "FunctionDef")
                returns[string(get(node, "name").scalar())] = value;
            syntax.items(body, [&](AuthoredNode statement) { walk(statement); });
            constants = std::move(outer);
            return;
        }
        syntax.pairs(node, [&](AuthoredNode, AuthoredNode value) { walk(value); });
        syntax.items(node, [&](AuthoredNode value) { walk(value); });
    }

public:
    PythonConfig(Report& report, const string& path, const Schema& schema, std::string_view input)
        : report(report), path(path), schema(schema), syntax(report, path, input) {}

    void check() { walk(syntax.root()); }
};
} // namespace audit
