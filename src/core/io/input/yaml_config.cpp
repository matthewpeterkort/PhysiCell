#include "yaml_config.h"

#include <yaml.h>

#include <algorithm>
#include <charconv>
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
    return {reinterpret_cast<const char*>(node.data.scalar.value), node.data.scalar.length};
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

}

struct Config_File::Document
{
    yaml_document_t data{};
    ~Document() { yaml_document_delete(&data); }
};

Config_File::Config_File(const std::string& path)
{
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!file)
        throw std::invalid_argument("Cannot open model configuration " + path);

    Parser parser;
    yaml_parser_set_input_file(&parser.parser, file.get());
    auto document = std::make_unique<Document>();
    parser.load(document->data);
    const auto* root = yaml_document_get_root_node(&document->data);
    if (!root || root->type != YAML_MAPPING_NODE)
        throw std::invalid_argument("Expected a YAML mapping in model configuration " + path);

    Document extra;
    parser.load(extra.data);
    if (yaml_document_get_root_node(&extra.data))
        throw std::invalid_argument("Expected a single YAML document in " + path);

    std::unordered_set<int> active, validated;
    validate_node(document->data, 1, active, validated, 0);
    document_ = std::move(document);
}

Config_File::~Config_File() = default;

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

Config_Node Config_File::root(std::string_view record) const
{
    const Config_Node document{&document_->data, 1};
    if (record.empty()) return document;
    const auto selected = document.require("records").require(record);
    if (yaml_document_get_node(&document_->data, selected.index_)->type != YAML_MAPPING_NODE)
        throw std::invalid_argument(selected.location() + ": expected a model mapping for " + std::string(record));
    return selected;
}

std::string Config_Node::location() const
{
    if (binary_) return "FlatBuffer model";
    return PhysiCell::location(yaml_document_get_node(document_, index_)->start_mark);
}

Config_Node::Kind Config_Node::kind() const
{
    if (binary_) return binary_->kind;
    const auto type = yaml_document_get_node(document_, index_)->type;
    if (type == YAML_MAPPING_NODE) return Kind::mapping;
    if (type == YAML_SEQUENCE_NODE) return Kind::sequence;
    return Kind::scalar;
}

Config_Node Config_Node::get(std::string_view key) const
{
    if (!*this)
        return {};
    if (kind() != Kind::mapping)
        throw std::invalid_argument(location() + ": expected a mapping when reading " + std::string(key));
    if (binary_)
    {
        for (const auto& child : binary_->children)
            if (child.key == key) return Config_Node(&child, values_);
        return {};
    }
    const auto* node = yaml_document_get_node(document_, index_);
    for (auto* pair = node->data.mapping.pairs.start; pair != node->data.mapping.pairs.top; ++pair)
        if (scalar(*yaml_document_get_node(document_, pair->key)) == key)
            return {document_, pair->value, values_};
    return {};
}

Config_Node Config_Node::require(std::string_view key) const
{
    if (const auto field = get(key))
        return field;
    throw std::invalid_argument((*this ? location() : "YAML configuration") +
                                ": missing required field " + std::string(key));
}

void Config_Node::check_keys(std::span<const char* const> allowed, std::string_view section,
                             std::string_view context) const
{
    for (const auto& [key, value] : members())
    {
        if (std::find(allowed.begin(), allowed.end(), key) != allowed.end()) continue;
        auto message = value.location() + ": Unknown " + std::string(section) + " setting " + key;
        if (!context.empty()) message += " for " + std::string(context);
        throw std::invalid_argument(message);
    }
}

std::vector<Config_Node> Config_Node::items() const
{
    if (!*this)
        return {};
    if (kind() != Kind::sequence)
        throw std::invalid_argument(location() + ": expected a sequence");
    if (binary_)
    {
        std::vector<Config_Node> result;
        result.reserve(binary_->children.size());
        for (const auto& child : binary_->children)
            result.push_back(Config_Node(&child, values_));
        return result;
    }
    const auto* node = yaml_document_get_node(document_, index_);
    std::vector<Config_Node> result;
    result.reserve(node->data.sequence.items.top - node->data.sequence.items.start);
    for (auto* item = node->data.sequence.items.start; item != node->data.sequence.items.top; ++item)
        result.push_back(Config_Node(document_, *item, values_));
    return result;
}

std::vector<std::pair<std::string, Config_Node>> Config_Node::members() const
{
    if (!*this)
        return {};
    if (kind() != Kind::mapping)
        throw std::invalid_argument(location() + ": expected a mapping");
    if (binary_)
    {
        std::vector<std::pair<std::string, Config_Node>> result;
        result.reserve(binary_->children.size());
        for (const auto& child : binary_->children)
            result.emplace_back(child.key, Config_Node(&child, values_));
        return result;
    }
    const auto* node = yaml_document_get_node(document_, index_);
    std::vector<std::pair<std::string, Config_Node>> result;
    for (auto* pair = node->data.mapping.pairs.start; pair != node->data.mapping.pairs.top; ++pair)
        result.emplace_back(scalar(*yaml_document_get_node(document_, pair->key)),
                            Config_Node(document_, pair->value, values_));
    return result;
}

const char* Config_Node::as_string(const char* fallback) const
{
    if (!*this)
        return fallback;
    if (auto text = this->value<std::string>()) return text->c_str();
    if (kind() != Kind::scalar)
        throw std::invalid_argument(location() + ": expected a scalar");
    if (binary_) return binary_->text.c_str();
    const auto* node = yaml_document_get_node(document_, index_);
    return reinterpret_cast<const char*>(node->data.scalar.value);
}

double Config_Node::as_double(double fallback) const
{
    if (!*this)
        return fallback;
    if (auto number = this->value<double>()) return *number;
    if (auto integer = this->value<std::int64_t>()) return static_cast<double>(*integer);
    if (auto count = this->value<std::uint32_t>()) return *count;
    const auto* text = as_string();
    char* end = nullptr;
    errno = 0;
    const auto value = std::strtod(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(value))
        throw std::invalid_argument(location() + ": expected a finite number");
    return value;
}

int Config_Node::as_int(int fallback) const
{
    if (!*this)
        return fallback;
    if (auto integer = this->value<std::int64_t>(); integer && std::in_range<int>(*integer))
        return static_cast<int>(*integer);
    const std::string_view text = as_string();
    int value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument(location() + ": expected an integer");
    return value;
}

std::size_t Config_Node::as_size(std::size_t fallback) const
{
    if (!*this)
        return fallback;
    if (auto integer = this->value<std::int64_t>(); integer && std::in_range<std::size_t>(*integer))
        return static_cast<std::size_t>(*integer);
    const std::string_view text = as_string();
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument(location() + ": expected a nonnegative integer that fits size_t");
    return value;
}

bool Config_Node::as_bool(bool fallback) const
{
    if (!*this)
        return fallback;
    if (auto flag = this->value<bool>()) return *flag;
    const std::string_view text = as_string();
    if (text == "true" || text == "True" || text == "TRUE")
        return true;
    if (text == "false" || text == "False" || text == "FALSE")
        return false;
    throw std::invalid_argument(location() + ": expected true or false");
}

}
