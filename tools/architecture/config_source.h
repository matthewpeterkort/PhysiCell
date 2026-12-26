#pragma once
#include "source.h"
#include <yaml.h>
#include <cmath>
#include <cstdlib>

namespace audit
{
struct AuthoredNode
{
    const yaml_node_t* node = nullptr;
    std::string_view scalar() const
    {
        if (!node || node->type != YAML_SCALAR_NODE)
            return {};
        return {reinterpret_cast<const char*>(node->data.scalar.value), node->data.scalar.length};
    }
    int line() const { return node ? static_cast<int>(node->start_mark.line) + 1 : 1; }
};

class AuthoredYaml
{
    yaml_document_t document{};
    bool loaded = false;

public:
    AuthoredYaml(Report& report, const string& path, std::string_view source)
    {
        yaml_parser_t parser;
        if (!yaml_parser_initialize(&parser))
            throw std::runtime_error("Cannot initialize libyaml");
        yaml_parser_set_input_string(&parser, reinterpret_cast<const unsigned char*>(source.data()), source.size());
        loaded = yaml_parser_load(&parser, &document);
        if (!loaded)
            report.add(path, static_cast<int>(parser.problem_mark.line) + 1, "PC710",
                       parser.problem ? parser.problem : "Invalid YAML.", "Correct the YAML syntax.");
        yaml_parser_delete(&parser);
    }

    ~AuthoredYaml() { if (loaded) yaml_document_delete(&document); }
    AuthoredYaml(const AuthoredYaml&) = delete;
    AuthoredYaml& operator=(const AuthoredYaml&) = delete;

    AuthoredNode root() { return {loaded ? yaml_document_get_root_node(&document) : nullptr}; }
    AuthoredNode at(int index) { return {yaml_document_get_node(&document, index)}; }

    void nodes(auto visit) const
    {
        if (!loaded)
            return;
        for (const auto* node = document.nodes.start; node != document.nodes.top; ++node)
            visit(AuthoredNode{node});
    }

    void pairs(AuthoredNode mapping, auto visit)
    {
        if (!mapping.node || mapping.node->type != YAML_MAPPING_NODE)
            return;
        for (auto pair = mapping.node->data.mapping.pairs.start; pair != mapping.node->data.mapping.pairs.top; ++pair)
            visit(at(pair->key), at(pair->value));
    }

    void items(AuthoredNode sequence, auto visit)
    {
        if (!sequence.node || sequence.node->type != YAML_SEQUENCE_NODE)
            return;
        for (auto item = sequence.node->data.sequence.items.start; item != sequence.node->data.sequence.items.top; ++item)
            visit(at(*item));
    }
};
} // namespace audit

namespace audit
{
// A partial, ordered authoring tree. Unknown expressions carry their source
// location but can never establish equivalence with a default.
struct ConfigNode
{
    enum Kind { unknown, text, number, boolean, mapping, sequence };
    Kind kind = unknown;
    int line = 1;
    string value;
    std::vector<string> keys;
    std::vector<ConfigNode> children;

    ConfigNode() = default;
    ConfigNode(Kind kind, int line, string value = {}) : kind(kind), line(line), value(std::move(value)) {}

    const ConfigNode* get(std::string_view key) const
    {
        const auto found = std::ranges::find(keys, key);
        return found == keys.end() ? nullptr : &children[found - keys.begin()];
    }

    const ConfigNode& at(std::string_view key) const
    {
        static const ConfigNode missing;
        if (auto* found = get(key))
            return *found;
        return missing;
    }

    void add(string key, ConfigNode child)
    {
        keys.push_back(std::move(key));
        children.push_back(std::move(child));
    }

    std::optional<double> numeric() const
    {
        if (kind != number && kind != text)
            return {};
        const char* start = value.c_str();
        char* end = nullptr;
        const auto parsed = std::strtod(start, &end);
        if (start == end || *end || !std::isfinite(parsed))
            return {};
        return parsed;
    }

    std::optional<bool> flag() const
    {
        if (kind == boolean || kind == text)
        {
            if (value == "true") return true;
            if (value == "false") return false;
        }
        return {};
    }

    std::string_view str() const { return kind == text ? value : std::string_view{}; }

    bool known_mapping() const
    {
        return kind == mapping && std::ranges::none_of(keys, [](const auto& key) { return key.empty(); }) &&
               Names(keys.begin(), keys.end()).size() == keys.size();
    }

    bool equivalent(const ConfigNode& other) const
    {
        if (kind != other.kind || kind == unknown || keys != other.keys || children.size() != other.children.size())
            return false;
        if (kind == number && numeric())
            return numeric() == other.numeric();
        return value == other.value && std::ranges::equal(children, other.children, [](const auto& left, const auto& right) {
            return left.equivalent(right);
        });
    }

    std::size_t leaves() const
    {
        if (kind == text || kind == number || kind == boolean)
            return 1;
        std::size_t count = 0;
        for (const auto& child : children)
            count += child.leaves();
        return count;
    }

};

inline ConfigNode authored_tree(AuthoredYaml& yaml, AuthoredNode node, std::set<const yaml_node_t*>& active)
{
    ConfigNode result{ConfigNode::unknown, node.line()};
    if (!node.node || !active.insert(node.node).second)
        return result;
    switch (node.node->type)
    {
    case YAML_MAPPING_NODE:
        result.kind = ConfigNode::mapping;
        yaml.pairs(node, [&](auto key, auto value) { result.add(string(key.scalar()), authored_tree(yaml, value, active)); });
        break;
    case YAML_SEQUENCE_NODE:
        result.kind = ConfigNode::sequence;
        yaml.items(node, [&](auto value) { result.children.push_back(authored_tree(yaml, value, active)); });
        break;
    case YAML_SCALAR_NODE:
        result.kind = ConfigNode::text;
        result.value = node.scalar();
        if (node.node->data.scalar.style == YAML_PLAIN_SCALAR_STYLE)
        {
            if (result.flag()) result.kind = ConfigNode::boolean;
            else if (result.numeric()) result.kind = ConfigNode::number;
            else if (result.value == "null" || result.value == "~") result.kind = ConfigNode::unknown;
        }
        break;
    default:
        break;
    }
    active.erase(node.node);
    return result;
}

inline ConfigNode authored_tree(AuthoredYaml& yaml)
{
    std::set<const yaml_node_t*> active;
    return authored_tree(yaml, yaml.root(), active);
}
} // namespace audit
