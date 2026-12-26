#pragma once
#include "source.h"
#include <yaml.h>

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
