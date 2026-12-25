#include "io/input/model_config.h"
#include "physicell_api/yaml_generated.h"

#include <charconv>
#include <optional>
#include <stdexcept>
#include <type_traits>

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
        values_.emplace(node.index_, &text);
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
        values_.emplace(node.index_, &*field);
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
        values_.emplace(node.index_, &number);
    }
};

Model_Config::Model_Config(Config_Node source)
    : model_(std::make_unique<physicell_api::ModelT>()), root_(source)
{
    Model_Reader reader(source, values_);
    visit(*model_, reader);
    root_.values_ = &values_;
}

Model_Config::~Model_Config() = default;

}
