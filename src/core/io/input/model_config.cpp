#include "io/input/model_config.h"
#include "physicell_api/yaml_generated.h"

#include <charconv>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace PhysiCell {

// Bind each leaf to stable storage in the generated object. A YAML alias can
// denote the same scalar in multiple fields. The original token remains
// available for alternate interpretations and for reader-specific diagnostics.
class Model_Reader
{
public:
    Model_Reader(Config_Node node, Config_Values& values) : node_(node), values_(values) {}

    template<class T>
    void operator()(const char* key, T& field)
    {
        if (const auto child = node_.get(key))
            read(child, field);
    }

private:
    Config_Node node_;
    Config_Values& values_;

    void read(Config_Node node, std::string& text)
    {
        if (node.kind() != Config_Node::Kind::scalar) return;
        text = node.as_string();
        values_.emplace(node.key(), &text);
    }

    template<class T>
    void read(Config_Node node, std::optional<T>& field)
    {
        if (node.kind() != Config_Node::Kind::scalar) return;
        // Disabled blocks and partial inputs may contain unused tokens. Leave
        // invalid tokens unbound so the consuming reader reports its usual error.
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
        {
            const std::string_view token = node.as_string();
            T number{};
            const auto end = token.data() + token.size();
            const auto result = std::from_chars(token.data(), end, number);
            if (result.ec != std::errc{} || result.ptr != end) return;
            field = number;
        }
        else
        {
            try
            {
                if constexpr (std::is_same_v<T, bool>) field = node.as_bool();
                else field = node.as_double();
            }
            catch (const std::invalid_argument&) { return; }
        }
        values_.emplace(node.key(), &*field);
    }

    template<class T>
    void read(Config_Node node, std::unique_ptr<T>& field)
    {
        if (node.kind() != Config_Node::Kind::mapping) return;
        field = std::make_unique<T>();
        Model_Reader reader(node, values_);
        visit(*field, reader);
    }

    void read(Config_Node node, std::unique_ptr<physicell_api::NumberMapT>& field)
    {
        field = std::make_unique<physicell_api::NumberMapT>();
        read(node, field->entries);
    }

    void read(Config_Node node, std::unique_ptr<physicell_api::YamlValueT>& field)
    {
        field = std::make_unique<physicell_api::YamlValueT>();
        switch (node.kind())
        {
            case Config_Node::Kind::mapping: read(node, field->mapping); break;
            case Config_Node::Kind::sequence: read(node, field->sequence); break;
            case Config_Node::Kind::scalar: read(node, field->scalar); break;
        }
    }

    template<class T>
    void read(Config_Node node, std::vector<T>& field)
    {
        if constexpr (requires(T entry) { entry->key; entry->value; })
        {
            if (node.kind() != Config_Node::Kind::mapping) return;
            for (const auto& [key, value] : node.members())
            {
                auto& entry = field.emplace_back(std::make_unique<typename T::element_type>());
                entry->key = key;
                read(value, entry->value);
            }
        }
        else
        {
            if (node.kind() != Config_Node::Kind::sequence) return;
            const auto items = node.items();
            field.reserve(items.size());
            for (const auto item : items)
                read(item, field.emplace_back());
        }
    }

    void read(Config_Node node, double& number)
    {
        if (node.kind() != Config_Node::Kind::scalar) return;
        try { number = node.as_double(); }
        catch (const std::invalid_argument&) { return; }
        values_.emplace(node.key(), &number);
    }
};

Model_Config::Model_Config(Config_Node source)
{
    bind(source);
}

void Model_Config::bind(Config_Node source)
{
    model_ = std::make_unique<physicell_api::ModelT>();
    root_ = source;
    Model_Reader reader(source, values_);
    visit(*model_, reader);
    root_.values_ = &values_;
}

namespace
{
// Read presence from the wire. UnPack alone merges missing strings and
// vectors with explicit empty ones, which can clear inherited settings.
using Kind = Config_Node::Kind;

void read_binary(Binary_Node& node, const auto* table);
void read_binary(Binary_Node& node, const physicell_api::YamlValue* value);
void read_binary(Binary_Node& node, const physicell_api::NumberMap* value);

void read_binary(Binary_Node& node, const flatbuffers::String* value)
{
    node.kind = Kind::scalar;
    node.text = value->str();
    if (node.text.find('\0') != std::string::npos)
        throw std::invalid_argument("Embedded null in FlatBuffer string");
}

template<class T> requires std::is_arithmetic_v<T>
void read_binary(Binary_Node& node, T value)
{
    node.kind = Kind::scalar;
    if constexpr (std::is_same_v<T, bool>)
        node.text = value ? "true" : "false";
    else
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("Expected a finite FlatBuffer number");
        char text[64];
        const auto result = std::to_chars(text, text + sizeof(text), value);
        if (result.ec != std::errc{})
            throw std::invalid_argument("Invalid FlatBuffer number");
        node.text.assign(text, result.ptr);
    }
}

template<class T>
void read_binary(Binary_Node& node, std::optional<T> value)
{
    read_binary(node, *value);
}

template<class T>
void read_binary(Binary_Node& node, const flatbuffers::Vector<T>* values)
{
    node.children.reserve(values->size());
    if constexpr (requires { values->Get(0)->key(); values->Get(0)->value(); })
    {
        std::unordered_set<std::string_view> keys;
        for (const auto* entry : *values)
        {
            if (!entry->key() || !entry->key()->size() ||
                entry->key()->string_view().find('\0') != std::string_view::npos || !entry->value() ||
                !keys.insert(entry->key()->string_view()).second)
                throw std::invalid_argument("Invalid or duplicate FlatBuffer map entry");
            auto& child = node.children.emplace_back();
            child.key = entry->key()->str();
            read_binary(child, entry->value());
        }
    }
    else
    {
        node.kind = Kind::sequence;
        for (const auto item : *values)
            read_binary(node.children.emplace_back(), item);
    }
}

void read_binary(Binary_Node& node, const physicell_api::YamlValue* value)
{
    if ((value->mapping() != nullptr) + (value->sequence() != nullptr) + (value->scalar() != nullptr) != 1)
        throw std::invalid_argument("Expected exactly one FlatBuffer metadata value");
    if (value->mapping()) read_binary(node, value->mapping());
    else if (value->sequence()) read_binary(node, value->sequence());
    else read_binary(node, value->scalar());
}

void read_binary(Binary_Node& node, const physicell_api::NumberMap* value)
{
    if (value->entries()) read_binary(node, value->entries());
}

void read_binary(Binary_Node& node, const auto* table)
{
    using Traits = typename std::remove_cvref_t<decltype(*table)>::Traits;
    const auto add = [&](const char* name, auto field) {
        if (!field) return;
        auto& child = node.children.emplace_back();
        child.key = name;
        read_binary(child, field);
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (add(Traits::field_names[I], table->template get_field<I>()), ...);
    }(std::make_index_sequence<Traits::fields_number>{});
}
}

Model_Config::Model_Config(std::span<const std::uint8_t> buffer)
{
    if (buffer.empty() || buffer.size() >= FLATBUFFERS_MAX_BUFFER_SIZE)
        throw std::invalid_argument("Invalid FlatBuffer model size");
    flatbuffers::Verifier verifier(buffer.data(), buffer.size());
    if (!physicell_api::VerifyModelBuffer(verifier))
        throw std::invalid_argument("Invalid or truncated FlatBuffer model");
    const auto* table = physicell_api::GetModel(buffer.data());
    binary_ = std::make_unique<Binary_Node>();
    read_binary(*binary_, table);
    bind(Config_Node(binary_.get()));
}

Model_Config::~Model_Config() = default;

}
