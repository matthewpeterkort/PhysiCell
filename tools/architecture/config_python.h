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
    Names yaml_modules;
    Names yaml_loaders;
    std::map<string, string> constructors;
    std::map<string, AuthoredNode> constants;
    std::map<string, AuthoredNode> returns;
    std::map<string, AuthoredNode> functions;
    using Bindings = std::map<string, ConfigNode>;
    Names active_functions;
    Names named_entries;

    void convention(AuthoredNode node, const string& message, const string& fix)
    {
        report.add(path, line(node), "PC711", message, fix);
    }

    bool generated_internal(const string& name)
    {
        return name.ends_with('T') && schema.wire.contains(name.substr(0, name.size() - 1));
    }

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
        if (module == "examples" || module.starts_with("examples.") ||
            (from && get(node, "level").scalar() != "0" && !get(node, "level").scalar().empty()))
            convention(node, "The model imports construction code from another example.",
                       "Keep experiment-specific fragments inside model.py.");
        syntax.items(get(node, "names"), [&](AuthoredNode imported) {
            const auto symbol = string(get(imported, "name").scalar());
            auto alias = string(get(imported, "asname").scalar());
            if (alias.empty() || alias == "null")
                alias = symbol;
            if (symbol == "examples" || symbol.starts_with("examples.") ||
                (symbol != "model" && fs::is_regular_file(fs::path("examples") / symbol / "model.py")) ||
                (from && fs::is_regular_file(fs::path("examples") / string(module) / "model.py")))
                convention(node, "The model imports construction code from another example.",
                           "Keep experiment-specific fragments inside model.py.");
            if ((module.starts_with("physicell_api") && (generated_internal(symbol) || module != "physicell_api")) ||
                symbol.starts_with("physicell_api."))
                convention(node, "Low-level generated FlatBuffers import.",
                           "Import authoring records from physicell_api.");
            if (!from && symbol == "yaml")
                yaml_modules.insert(alias);
            if (from && module == "yaml" && one(symbol, {"load", "safe_load", "full_load", "unsafe_load"}))
                yaml_loaders.insert(alias);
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
        const std::string_view field_type = property.type;
        const auto element = field_type.starts_with('[') ? field_type.substr(1, field_type.size() - 2) : field_type;
        if (configuration_number_or_bool(element))
        {
            const auto check_scalar = [&](AuthoredNode item) {
                item = resolve(item);
                if (literal(item))
                    report.add(path, line(item), "PC713", property.qualified + " uses text for a number or boolean.",
                               "Pass a Python number or boolean.");
            };
            if (one(type(value), {"List", "Tuple"}))
            {
                const auto end = get(value, "end_line").scalar();
                if (inline_configuration_vector(schema, property) && !end.empty() &&
                    end != get(value, "line").scalar())
                    report.add(path, line(value), "PC713", property.qualified + " spans multiple lines.",
                               "Write the vector on one line, such as [-32, 0, 0].");
                syntax.items(get(value, "elts"), check_scalar);
            }
            else
                check_scalar(value);
        }
        if (!schema.attribute(property.qualified, "authoring_default").empty() &&
            matches_authoring_default(schema, property, normalized(value)))
            report.add(path, line(value), "PC713", property.qualified + " repeats its declared default.",
                       "Omit the keyword to use its default.");

        if (property.type == "string")
            check_identifier(property.qualified, value);
        else if (property.type == "[string]")
            syntax.items(get(value, "elts"), [&](AuthoredNode item) { check_identifier(property.qualified, item); });
        else if (property.type.starts_with('['))
        {
            const auto child = property.type.substr(1, property.type.size() - 2);
            const auto map_key = schema.attribute(property.qualified, "map_key");
            if (!map_key.empty())
            {
                if (type(value) == "List" && schema.attribute(property.qualified, "sequence_role") != R"("repeated_updates")")
                    syntax.items(get(value, "elts"), [&](AuthoredNode item) {
                        item = resolve(item);
                        if (type(item) == "Call" && constructor(get(item, "func")) == child)
                            convention(item, "Manual named entry record " + child + ".",
                                       "Use an ordered mapping keyed by each record's identifier.");
                    });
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
            }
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
        if (!schema.wire.contains(table))
            return;
        node = resolve(node);
        if (table == "NumberMap")
        {
            if (const auto field = config_field(schema, "NumberEntry", "value"))
                dictionary(node, [&](const string&, AuthoredNode, AuthoredNode value) { check_value(*field, value); });
            return;
        }
        if (type(node) == "Dict" || (one(table, {"Behavior", "Signal"}) && literal(node)))
            convention(node, "Structured " + table + " input requires a typed constructor.",
                       "Use api." + table + "(...) for this record.");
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


    ConfigNode normalized(AuthoredNode node, const Bindings& bindings = {}, int depth = 0)
    {
        ConfigNode result{ConfigNode::unknown, line(node)};
        if (!node.node || depth > 64)
            return result;
        const auto kind = type(node);
        const auto evaluate = [&](AuthoredNode child) { return normalized(child, bindings, depth + 1); };
        if (kind == "Name")
        {
            const auto name = string(get(node, "id").scalar());
            if (const auto found = bindings.find(name); found != bindings.end())
                return found->second;
            if (const auto found = constants.find(name); found != constants.end())
                return evaluate(found->second);
        }
        else if (kind == "Constant")
        {
            const auto literal_kind = get(node, "literal_kind").scalar();
            result.value = get(node, "value").scalar();
            if (literal_kind == "str")
                result.kind = ConfigNode::text;
            else if (literal_kind == "bool")
                result.kind = ConfigNode::boolean;
            else if (literal_kind == "int" || literal_kind == "float")
                result.kind = ConfigNode::number;
        }
        else if (kind == "Dict")
        {
            result.kind = ConfigNode::mapping;
            std::vector<AuthoredNode> keys;
            syntax.items(get(node, "keys"), [&](AuthoredNode key) { keys.push_back(key); });
            std::size_t index = 0;
            syntax.items(get(node, "values"), [&](AuthoredNode value) {
                const auto key = evaluate(keys.at(index++));
                result.add(string(key.str()), evaluate(value));
            });
        }
        else if (kind == "List" || kind == "Tuple")
        {
            result.kind = ConfigNode::sequence;
            syntax.items(get(node, "elts"), [&](AuthoredNode item) { result.children.push_back(evaluate(item)); });
        }
        else if (kind == "UnaryOp")
        {
            const auto op = type(get(node, "op"));
            result = evaluate(get(node, "operand"));
            if (result.kind != ConfigNode::number || !one(op, {"UAdd", "USub"}))
                return {ConfigNode::unknown, line(node)};
            if (op == "USub")
                result.value = result.value.starts_with('-') ? result.value.substr(1) : "-" + result.value;
        }
        else if (kind == "BinOp")
        {
            const auto op = type(get(node, "op"));
            auto left = evaluate(get(node, "left"));
            auto right = evaluate(get(node, "right"));
            if (op == "Add" && left.kind == ConfigNode::text && right.kind == ConfigNode::text)
                return {ConfigNode::text, line(node), left.value + right.value};
            if (op == "Mult")
            {
                if (right.kind == ConfigNode::sequence)
                    std::swap(left, right);
                const auto count = right.kind == ConfigNode::number ? right.numeric() : std::nullopt;
                if (left.kind == ConfigNode::sequence && count && *count >= 0 && *count <= 4096 &&
                    std::trunc(*count) == *count && left.children.size() * *count <= 100'000)
                {
                    result.kind = ConfigNode::sequence;
                    for (int i = 0; i < static_cast<int>(*count); ++i)
                        result.children.insert(result.children.end(), left.children.begin(), left.children.end());
                }
            }
        }
        else if (kind == "Call")
        {
            const auto func = get(node, "func");
            const auto name = constructor(func);
            if (schema.wire.contains(name))
            {
                result.kind = ConfigNode::mapping;
                syntax.items(get(node, "args"), [&](AuthoredNode) { result.add("", {}); });
                syntax.items(get(node, "keywords"), [&](AuthoredNode keyword) {
                    result.add(string(get(keyword, "arg").scalar()), evaluate(get(keyword, "value")));
                });
                if (name == "Model" && result.get("settings"))
                    return result.at("settings");
            }
            else if (type(func) == "Attribute" && get(func, "attr").scalar() == "from_object" &&
                     constructor(get(func, "value")) == "Model")
            {
                syntax.items(get(node, "args"), [&](AuthoredNode value) { result = evaluate(value); });
            }
            else if (type(func) == "Name")
            {
                const auto helper = string(get(func, "id").scalar());
                if (const auto found = functions.find(helper); found != functions.end() && active_functions.insert(helper).second)
                {
                    result = fragment(found->second, node, bindings, depth);
                    active_functions.erase(helper);
                }
            }
        }
        return result;
    }

    ConfigNode fragment(AuthoredNode function, AuthoredNode call = {}, const Bindings& outer = {}, int depth = 0)
    {
        const auto evaluate = [&](AuthoredNode argument) { return normalized(argument, outer, depth + 1); };
        const auto parameters = get(function, "args");
        if (get(parameters, "vararg").node && get(parameters, "vararg").scalar() != "null")
            return {};
        if (get(parameters, "kwarg").node && get(parameters, "kwarg").scalar() != "null")
            return {};
        Words positional;
        Bindings local;
        const auto register_parameter = [&](AuthoredNode argument) {
            auto name = string(get(argument, "arg").scalar());
            local.emplace(name, ConfigNode{});
            return name;
        };
        for (auto key : {"posonlyargs", "args"})
            syntax.items(get(parameters, key), [&](AuthoredNode argument) {
                positional.push_back(register_parameter(argument));
            });
        std::vector<ConfigNode> defaults;
        syntax.items(get(parameters, "defaults"), [&](AuthoredNode argument) { defaults.push_back(normalized(argument)); });
        for (std::size_t index = 0; index < defaults.size() && index < positional.size(); ++index)
            local.at(positional[positional.size() - defaults.size() + index]) = std::move(defaults[index]);
        Words keyword_only;
        syntax.items(get(parameters, "kwonlyargs"), [&](AuthoredNode argument) {
            keyword_only.push_back(register_parameter(argument));
        });
        std::size_t next = 0;
        syntax.items(get(parameters, "kw_defaults"), [&](AuthoredNode argument) {
            local.at(keyword_only.at(next++)) = normalized(argument);
        });
        bool supported = true;
        next = 0;
        syntax.items(get(call, "args"), [&](AuthoredNode argument) {
            if (next >= positional.size() || type(argument) == "Starred")
                supported = false;
            else
                local.at(positional[next++]) = evaluate(argument);
        });
        syntax.items(get(call, "keywords"), [&](AuthoredNode keyword) {
            const auto key = string(get(keyword, "arg").scalar());
            if (!local.contains(key))
                supported = false;
            else
                local.at(key) = evaluate(get(keyword, "value"));
        });

        ConfigNode result{ConfigNode::unknown, line(function)};
        bool returned = false;
        syntax.items(get(function, "body"), [&](AuthoredNode statement) {
            if (returned || !supported)
                return;
            const auto kind = type(statement);
            if (kind == "Return")
            {
                result = normalized(get(statement, "value"), local, depth + 1);
                returned = true;
            }
            else if (kind == "Assign" || kind == "AnnAssign")
            {
                const auto value = normalized(get(statement, "value"), local, depth + 1);
                const auto assign = [&](AuthoredNode target) {
                    supported &= type(target) == "Name";
                    local.insert_or_assign(string(get(target, "id").scalar()), value);
                };
                if (kind == "AnnAssign")
                    assign(get(statement, "target"));
                else
                    syntax.items(get(statement, "targets"), assign);
            }
            else if (kind != "Expr" || type(get(statement, "value")) != "Constant")
                supported = false;
        });
        return result;
    }

    bool yaml_path(AuthoredNode expression, int depth = 0)
    {
        if (depth > 16)
            return false;
        const auto node = resolve(expression);
        if (const auto value = literal(node))
            return one(fs::path(*value).extension().string(), {".yaml", ".yml"});
        bool found = false;
        syntax.pairs(node, [&](AuthoredNode, AuthoredNode child) { found |= yaml_path(child, depth + 1); });
        syntax.items(node, [&](AuthoredNode child) { found |= yaml_path(child, depth + 1); });
        return found;
    }

    void authoring_call(AuthoredNode node, const string& table)
    {
        const auto func = resolve(get(node, "func"));
        const auto attr = get(func, "attr").scalar();
        const auto base = get(func, "value");
        auto module = string(get(base, "id").scalar());
        if (generated_internal(table))
            convention(node, "Low-level generated FlatBuffers object " + table + ".",
                       "Use the public physicell_api authoring constructor.");
        if (named_entries.contains(table) || table == "NamedValue")
            convention(node, "Manual named entry record " + table + ".",
                       "Use an ordered mapping such as attack={\"tumor\": 0.1}.");
        const auto symbol = string(get(func, "id").scalar());
        if ((constructor(base) == "Model" &&
             one(string(attr), {"from_yaml", "from_xml", "from_file", "load", "load_config", "from_settings", "InitFromPackedBuf", "GetRootAs"})) ||
            (yaml_modules.contains(module) && one(string(attr), {"load", "safe_load", "full_load", "unsafe_load"})) ||
            yaml_loaders.contains(symbol) ||
            ((symbol == "open" || one(string(attr), {"open", "read_text", "read_bytes"})) && yaml_path(node)))
            convention(node, "The model loads configuration data from a file.",
                       "Construct the model independently with physicell_api records or dictionaries.");
        if (!table.empty() && schema.wire.contains(table))
            syntax.items(get(node, "keywords"), [&](AuthoredNode keyword) {
                const auto key = string(get(keyword, "arg").scalar());
                if (key != "null" && !key.empty() && !canonical_field(key))
                    convention(keyword, "Generated constructor keyword " + key + " is not lowercase snake_case.",
                               "Use the public snake_case keyword from the configuration reference.");
            });
    }
    void call(AuthoredNode node)
    {
        const auto table = constructor(get(node, "func"));
        authoring_call(node, table);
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
            auto outer_functions = functions;
            const auto name = string(get(node, "name").scalar());
            const auto body = get(node, "body");
            std::size_t statements = 0;
            AuthoredNode value;
            syntax.items(body, [&](AuthoredNode statement) {
                ++statements;
                if (type(statement) == "Return")
                    value = get(statement, "value");
            });
            if (statements == 1 && value.node && kind == "FunctionDef")
                returns[name] = value;
            syntax.items(body, [&](AuthoredNode statement) { walk(statement); });
            constants = std::move(outer);
            functions = std::move(outer_functions);
            if (kind == "FunctionDef")
                functions[name] = node;
            return;
        }
        syntax.pairs(node, [&](AuthoredNode, AuthoredNode value) { walk(value); });
        syntax.items(node, [&](AuthoredNode value) { walk(value); });
    }

public:
    PythonConfig(Report& report, const string& path, const Schema& schema, std::string_view input)
        : report(report), path(path), schema(schema), syntax(report, path, input)
    {
        for (const auto& [field, attributes] : schema.attributes)
        {
            const auto dot = field.find('.');
            if (!attributes.contains("map_value") || schema.attribute(field, "sequence_role") == R"("repeated_updates")")
                continue;
            if (const auto property = config_field(schema, field.substr(0, dot), field.substr(dot + 1)))
                if (property->type.starts_with('['))
                    named_entries.insert(property->type.substr(1, property->type.size() - 2));
        }
    }

    void check()
    {
        walk(syntax.root());
        if (const auto builder = functions.find("build_model"); builder != functions.end())
            CompactConfig(report, path, schema, fragment(builder->second)).check();
    }
};
} // namespace audit
