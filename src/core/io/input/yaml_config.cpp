#include "model_config.h"
#include "model_fields.h"
#include "physicell_api/yaml_generated.h"

#include <yaml.h>

#include <map>
#include <charconv>
#include <concepts>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <unordered_set>

namespace PhysiCell {

namespace {

std::string location(yaml_mark_t mark)
{
    return "YAML line " + std::to_string(mark.line + 1) + ", column " + std::to_string(mark.column + 1);
}

std::string_view scalar(const yaml_node_t& node)
{
    if (node.type != YAML_SCALAR_NODE)
        throw std::invalid_argument(location(node.start_mark) + ": expected a scalar");
    const std::string_view text{reinterpret_cast<const char*>(node.data.scalar.value), node.data.scalar.length};
    if (text.find('\0') != text.npos)
        throw std::invalid_argument(location(node.start_mark) + ": embedded null in scalar");
    return text;
}

struct Parser
{
    yaml_parser_t parser{};

    Parser()
    {
        if (!yaml_parser_initialize(&parser))
            throw std::bad_alloc();
    }

    ~Parser() { yaml_parser_delete(&parser); }

    void load(yaml_document_t& document)
    {
        if (!yaml_parser_load(&parser, &document))
            throw std::invalid_argument(location(parser.problem_mark) + ": " + parser.problem);
    }
};

void validate_node(yaml_document_t& document, int index, std::unordered_set<int>& active,
                   std::unordered_set<int>& validated, unsigned int depth)
{
    if (validated.contains(index))
        return;
    auto* node = yaml_document_get_node(&document, index);
    if (depth > 64 || !active.insert(index).second)
        throw std::invalid_argument(location(node->start_mark) +
                                    ": cyclic or excessively nested configuration");

    if (node->type == YAML_MAPPING_NODE)
    {
        std::unordered_set<std::string_view> keys;
        for (auto* pair = node->data.mapping.pairs.start; pair != node->data.mapping.pairs.top; ++pair)
        {
            const auto* key = yaml_document_get_node(&document, pair->key);
            if (key->type != YAML_SCALAR_NODE || scalar(*key).empty())
                throw std::invalid_argument(location(key->start_mark) + ": expected a nonempty mapping key");
            if (!keys.insert(scalar(*key)).second)
                throw std::invalid_argument(location(key->start_mark) + ": duplicate key " +
                                            std::string(scalar(*key)));
            validate_node(document, pair->value, active, validated, depth + 1);
        }
    }
    else if (node->type == YAML_SEQUENCE_NODE)
        for (auto* item = node->data.sequence.items.start; item != node->data.sequence.items.top; ++item)
            validate_node(document, *item, active, validated, depth + 1);

    active.erase(index);
    validated.insert(index);
}

struct Document
{
    yaml_document_t data{};
    ~Document() { yaml_document_delete(&data); }
};

const yaml_node_t* member(yaml_document_t& doc, const yaml_node_t& node, std::string_view name)
{
    if (node.type == YAML_MAPPING_NODE)
        for (auto* pair = node.data.mapping.pairs.start; pair != node.data.mapping.pairs.top; ++pair)
            if (scalar(*yaml_document_get_node(&doc, pair->key)) == name)
                return yaml_document_get_node(&doc, pair->value);
    throw std::invalid_argument(location(node.start_mark) + ": missing required field " + std::string(name));
}

class Model_Reader
{
public:
    Model_Reader(yaml_document_t& doc, const yaml_node_t& node, std::string_view section)
        : doc_(doc), section_(section)
    {
        mapping(node, [&](auto key, const auto& value) { fields_.emplace(key, &value); });
    }

    template<class T>
    bool operator()(const char* key, T& field)
    {
        const auto found = fields_.find(key);
        if (found == fields_.end()) return false;
        read(*found->second, field, key);
        fields_.erase(found);
        return true;
    }

    template<class T>
    void inline_record(const char*, std::unique_ptr<T>& field)
    {
        const auto before = fields_.size();
        auto nested = std::make_unique<T>();
        visit(*nested, *this);
        if (fields_.size() != before)
            field = std::move(nested);
    }

    template<class T>
    bool numbers(const char* key, std::vector<T>& field)
    {
        const auto found = fields_.find(key);
        if (found == fields_.end()) return false;
        if (found->second->type != YAML_SCALAR_NODE)
            return (*this)(key, field);
        read(*found->second, field.emplace_back(), key);
        fields_.erase(found);
        return true;
    }

    template<class T, class Value = std::nullptr_t>
    bool entries(const char* key, std::vector<std::unique_ptr<T>>& field, std::string_view hidden,
                 std::string T::*identity, bool repeated, bool allow_empty,
                 Value projection = nullptr, bool T::*present = nullptr)
    {
        const auto found = fields_.find(key);
        if (found == fields_.end()) return false;
        const auto& node = *found->second;
        if (node.type == YAML_SEQUENCE_NODE &&
            (repeated || (allow_empty && node.data.sequence.items.start == node.data.sequence.items.top)))
        {
            const auto& items = node.data.sequence.items;
            for (auto* item = items.start; item != items.top; ++item)
                read(*yaml_document_get_node(&doc_, *item), field.emplace_back(), key);
        }
        else
            mapping(node, [&](auto name, const auto& value) {
                auto& row = *field.emplace_back(std::make_unique<T>());
                row.*identity = name;
                if constexpr (std::is_same_v<Value, std::nullptr_t>)
                {
                    Model_Reader reader(doc_, value, name);
                    if (reader.fields_.contains(hidden))
                        throw std::invalid_argument(location(value.start_mark) + ": map owns " + std::string(hidden));
                    visit(row, reader);
                    reader.check_keys();
                }
                else
                {
                    read(value, row.*projection, name);
                    if (present) row.*present = true;
                }
            });
        fields_.erase(found);
        return true;
    }

    void check_keys() const
    {
        if (fields_.empty()) return;
        const auto& [key, value] = *fields_.begin();
        const auto where = location(value->start_mark) + ": ";
        auto section = section_;
        if (section == "atp") section = "ATP";
        if (section == "conversions") section = "conversion";
        if (section == "medium_schedule") section = "medium schedule";
        throw std::invalid_argument(where + "Unknown " + std::string(section) + " setting " + std::string(key));
    }

private:
    yaml_document_t& doc_;
    std::string_view section_;
    std::map<std::string_view, const yaml_node_t*> fields_;

    void mapping(const yaml_node_t& node, auto consume)
    {
        if (node.type != YAML_MAPPING_NODE)
            throw std::invalid_argument(location(node.start_mark) + ": expected a mapping");
        for (auto* pair = node.data.mapping.pairs.start; pair != node.data.mapping.pairs.top; ++pair)
            consume(scalar(*yaml_document_get_node(&doc_, pair->key)), *yaml_document_get_node(&doc_, pair->value));
    }

    void read(const yaml_node_t& node, std::string& text, std::string_view)
    {
        text = scalar(node);
    }

    void read(const yaml_node_t& node, double& number, std::string_view key)
    {
        const auto text = scalar(node);
        char* end = nullptr;
        errno = 0;
        number = std::strtod(text.data(), &end);
        if (end == text.data() || *end || errno == ERANGE || !std::isfinite(number) ||
            text.find_first_not_of("0123456789+-.eE") != text.npos)
            throw std::invalid_argument(location(node.start_mark) + ": expected a finite number for " + std::string(key));
    }

    void read(const yaml_node_t& node, std::integral auto& number, std::string_view key)
    {
        auto text = scalar(node);
        if (text.starts_with('+'))
        {
            text.remove_prefix(1);
            if (text.empty() || text.front() < '0' || text.front() > '9')
                throw std::invalid_argument(location(node.start_mark) + ": expected an integer for " + std::string(key));
        }
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, number);
        if (result.ec != std::errc{} || result.ptr != end)
            throw std::invalid_argument(location(node.start_mark) + ": expected an integer for " + std::string(key));
    }

    template<class T>
    void read(const yaml_node_t& node, std::optional<T>& field, std::string_view key)
    {
        const auto text = scalar(node);
        if constexpr (std::is_same_v<T, bool>)
        {
            if (text == "true" || text == "True" || text == "TRUE") field = true;
            else if (text == "false" || text == "False" || text == "FALSE") field = false;
            else throw std::invalid_argument(location(node.start_mark) + ": expected true or false for " + std::string(key));
        }
        else read(node, field.emplace(), key);
    }

    template<class T>
    void read(const yaml_node_t& node, std::unique_ptr<T>& field, std::string_view key)
    {
        field = std::make_unique<T>();
        if constexpr (std::is_same_v<T, physicell_api::NumberMapT>)
            read(node, field->entries, key);
        else if constexpr (requires(T row) { selector_target(row); })
        {
            if (node.type == YAML_SCALAR_NODE)
                field->kind = scalar(node);
            else
            {
                unsigned count = 0;
                mapping(node, [&](auto kind, const auto& value) {
                    if (++count != 1)
                        throw std::invalid_argument(location(node.start_mark) + ": expected a single rule selector");
                    field->kind = kind;
                    const auto target = selector_target(*field);
                    if (target == "substrate") read(value, field->substrate, kind);
                    else if (target == "cell") read(value, field->cell, kind);
                    else if (target == "custom") read(value, field->custom, kind);
                    else if constexpr (requires { field->phase; })
                    {
                        if (target != "phase")
                            throw std::invalid_argument(location(node.start_mark) + ": unexpected selector target");
                        read(value, field->phase, kind);
                    }
                    else throw std::invalid_argument(location(node.start_mark) + ": unexpected selector target");
                });
                if (count != 1)
                    throw std::invalid_argument(location(node.start_mark) + ": expected a rule selector");
            }
        }
        else if constexpr (std::is_same_v<T, physicell_api::YamlValueT>)
        {
            field->mapping_present = node.type == YAML_MAPPING_NODE;
            field->sequence_present = node.type == YAML_SEQUENCE_NODE;
            field->scalar_present = node.type == YAML_SCALAR_NODE;
            if (field->mapping_present) read(node, field->mapping, key);
            else if (field->sequence_present) read(node, field->sequence, key);
            else read(node, field->scalar, key);
        }
        else
        {
            if constexpr (std::is_same_v<T, physicell_api::CustomDatumT>)
                if (node.type == YAML_SCALAR_NODE)
                {
                    read(node, field->value.emplace_back(), key);
                    field->value_present = true;
                    return;
                }
            Model_Reader reader(doc_, node, key);
            visit(*field, reader);
            reader.check_keys();
        }
    }

    template<class T>
    void read(const yaml_node_t& node, std::vector<T>& field, std::string_view key)
    {
        if constexpr (requires(T entry) { entry->key; entry->value; })
        {
            mapping(node, [&](auto name, const auto& value) {
                auto& entry = field.emplace_back(std::make_unique<typename T::element_type>());
                entry->key = name;
                if constexpr (requires { entry->value_present; }) entry->value_present = true;
                read(value, entry->value, name);
            });
        }
        else
        {
            if (node.type != YAML_SEQUENCE_NODE)
                throw std::invalid_argument(location(node.start_mark) + ": expected a sequence for " + std::string(key));
            const auto& items = node.data.sequence.items;
            field.reserve(items.top - items.start);
            for (auto* item = items.start; item != items.top; ++item)
                read(*yaml_document_get_node(&doc_, *item), field.emplace_back(), key);
        }
    }
};

}

Model_Config::Model_Config(const std::string& path, std::string_view record)
{
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!file)
        throw std::invalid_argument("Cannot open model configuration " + path);

    Parser parser;
    yaml_parser_set_input_file(&parser.parser, file.get());
    Document document;
    parser.load(document.data);
    const auto* root = yaml_document_get_root_node(&document.data);
    if (!root || root->type != YAML_MAPPING_NODE)
        throw std::invalid_argument("Expected a YAML mapping in model configuration " + path);

    Document extra;
    parser.load(extra.data);
    if (yaml_document_get_root_node(&extra.data))
        throw std::invalid_argument("Expected a single YAML document in " + path);

    std::unordered_set<int> active, validated;
    validate_node(document.data, 1, active, validated, 0);
    if (!record.empty())
    {
        root = member(document.data, *root, "records");
        root = member(document.data, *root, record);
    }
    Model_Reader reader(document.data, *root, "model");
    visit(model_, reader);
    validate_authoring(model_, Authoring_Check{});
    reader.check_keys();
}

void Model_Config::resolve_input_paths(const std::string& source_path)
{
    const auto root = std::filesystem::absolute(source_path).parent_path();
    const auto resolve = [&](std::string& filename) {
        if (!filename.empty())
            filename = (root / filename).string();
    };
    if (model_.initial)
        resolve(model_.initial->filename);
    if (const auto& field = model_.field_options)
    {
        if (const auto& initial = field->initial_condition)
            resolve(initial->filename);
    }
    for (const auto& rule_file : model_.rule_files)
        resolve(rule_file->filename);
    for (const auto& row : model_.insertions)
        resolve(row->positions);
    if (model_.matrix)
        resolve(model_.matrix->geometry);
    if (model_.vascular_supply)
        resolve(model_.vascular_supply->geometry);
}

std::pair<std::string, std::string> model_location(const std::string& path)
{
    const auto marker = path.rfind('#');
    const auto file = std::string_view(path).substr(0, marker);
    if (marker == std::string::npos || !(file.ends_with(".yaml") || file.ends_with(".yml")) ||
        std::filesystem::is_regular_file(path))
        return {path, {}};
    if (marker + 1 == path.size())
        throw std::invalid_argument("Missing YAML record in " + path);
    return {std::string(file), path.substr(marker + 1)};
}

}
