#include "yaml_config.h"

#include <yaml.h>
#include <google/protobuf/message.h>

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
    return PhysiCell::location(yaml_document_get_node(document_, index_)->start_mark);
}

bool Config_Node::is_mapping() const
{
    return *this && yaml_document_get_node(document_, index_)->type == YAML_MAPPING_NODE;
}

bool Config_Node::is_sequence() const
{
    return *this && yaml_document_get_node(document_, index_)->type == YAML_SEQUENCE_NODE;
}

bool Config_Node::is_null() const
{
    if (!*this) return false;
    const auto* node = yaml_document_get_node(document_, index_);
    if (node->type != YAML_SCALAR_NODE || node->data.scalar.style != YAML_PLAIN_SCALAR_STYLE) return false;
    const auto text = scalar(*node);
    return text.empty() || text == "~" || text == "null" || text == "Null" || text == "NULL";
}

Config_Node Config_Node::get(std::string_view key) const
{
    if (!*this)
        return {};
    const auto* node = yaml_document_get_node(document_, index_);
    if (node->type != YAML_MAPPING_NODE)
        throw std::invalid_argument(location() + ": expected a mapping when reading " + std::string(key));
    for (auto* pair = node->data.mapping.pairs.start; pair != node->data.mapping.pairs.top; ++pair)
        if (scalar(*yaml_document_get_node(document_, pair->key)) == key)
        {
            Config_Node child(document_, pair->value);
            if (!message_ || field_) return child;
            const auto* field = message_->GetDescriptor()->FindFieldByName(key);
            if (!field || field->is_map()) return child;
            const auto* reflection = message_->GetReflection();
            if (!field->is_repeated())
            {
                if (!reflection->HasField(*message_, field)) return child;
                if (field->message_type())
                {
                    const auto& nested = reflection->GetMessage(*message_, field);
                    child.message_ = &nested;
                    if (child.is_sequence())
                        child.field_ = nested.GetDescriptor()->FindFieldByName("values");
                    return child;
                }
            }
            child.message_ = message_;
            child.field_ = field;
            return child;
        }
    return {};
}

Config_Node Config_Node::require(std::string_view key) const
{
    if (const auto field = get(key))
        return field;
    throw std::invalid_argument((index_ ? location() : "YAML configuration") +
                                ": missing required field " + std::string(key));
}

std::vector<Config_Node> Config_Node::items() const
{
    if (!*this)
        return {};
    const auto* node = yaml_document_get_node(document_, index_);
    if (node->type != YAML_SEQUENCE_NODE)
        throw std::invalid_argument(location() + ": expected a sequence");
    std::vector<Config_Node> result;
    const auto count = node->data.sequence.items.top - node->data.sequence.items.start;
    result.reserve(count);
    const bool decoded_items = field_ && field_->is_repeated() && field_->message_type() &&
        message_->GetReflection()->FieldSize(*message_, field_) == count;
    for (auto* item = node->data.sequence.items.start; item != node->data.sequence.items.top; ++item)
    {
        Config_Node child(document_, *item);
        if (decoded_items)
            child.message_ = &message_->GetReflection()->GetRepeatedMessage(*message_, field_, result.size());
        result.push_back(child);
    }
    return result;
}

std::vector<std::pair<std::string, Config_Node>> Config_Node::members() const
{
    if (!*this)
        return {};
    const auto* node = yaml_document_get_node(document_, index_);
    if (node->type != YAML_MAPPING_NODE)
        throw std::invalid_argument(location() + ": expected a mapping");
    std::vector<std::pair<std::string, Config_Node>> result;
    for (auto* pair = node->data.mapping.pairs.start; pair != node->data.mapping.pairs.top; ++pair)
        result.emplace_back(scalar(*yaml_document_get_node(document_, pair->key)),
                            Config_Node(document_, pair->value));
    return result;
}

const char* Config_Node::as_string(const char* fallback) const
{
    if (!*this)
        return fallback;
    const auto* node = yaml_document_get_node(document_, index_);
    if (node->type != YAML_SCALAR_NODE)
        throw std::invalid_argument(location() + ": expected a scalar");
    return reinterpret_cast<const char*>(node->data.scalar.value);
}

double Config_Node::as_double(double fallback) const
{
    if (!*this)
        return fallback;
    if (field_ && !field_->is_repeated() && field_->cpp_type() == google::protobuf::FieldDescriptor::CPPTYPE_DOUBLE)
        return message_->GetReflection()->GetDouble(*message_, field_);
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
    if (field_ && !field_->is_repeated() && field_->cpp_type() == google::protobuf::FieldDescriptor::CPPTYPE_INT64)
    {
        const auto value = message_->GetReflection()->GetInt64(*message_, field_);
        if (!std::in_range<int>(value)) throw std::invalid_argument(location() + ": expected an integer");
        return static_cast<int>(value);
    }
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
    if (field_ && !field_->is_repeated() && field_->cpp_type() == google::protobuf::FieldDescriptor::CPPTYPE_BOOL)
        return message_->GetReflection()->GetBool(*message_, field_);
    const std::string_view text = as_string();
    if (text == "true" || text == "True" || text == "TRUE")
        return true;
    if (text == "false" || text == "False" || text == "FALSE")
        return false;
    throw std::invalid_argument(location() + ": expected true or false");
}

}
