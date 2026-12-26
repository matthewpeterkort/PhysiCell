#include "io/input/model_config.h"
#include "io/input/model_fields.h"
#include "physicell_api/yaml_generated.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace PhysiCell {

namespace
{
// Verify constraints that the structural FlatBuffers verifier cannot express.
void validate(const auto* table);
void validate(const physicell_api::YamlValue* value);
void validate(const physicell_api::NumberMap* value);

void validate(const flatbuffers::String* value)
{
    if (value->string_view().find('\0') != std::string::npos)
        throw std::invalid_argument("Embedded null in FlatBuffer string");
}

template<class T> requires std::is_arithmetic_v<T>
void validate(T value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("Expected a finite FlatBuffer number");
}

template<class T>
void validate(std::optional<T> value)
{
    validate(*value);
}

template<class T>
void validate(const flatbuffers::Vector<T>* values)
{
    if constexpr (requires { values->Get(0)->key(); values->Get(0)->value(); })
    {
        std::unordered_set<std::string_view> keys;
        for (const auto* entry : *values)
        {
            if (!entry->key() || !entry->key()->size() ||
                entry->key()->string_view().find('\0') != std::string_view::npos || !entry->value() ||
                !keys.insert(entry->key()->string_view()).second)
                throw std::invalid_argument("Invalid or duplicate FlatBuffer map entry");
            validate(entry->value());
        }
    }
    else
    {
        for (const auto item : *values)
            validate(item);
    }
}

void validate(const physicell_api::YamlValue* value)
{
    if ((value->mapping() != nullptr) + (value->sequence() != nullptr) + (value->scalar() != nullptr) != 1)
        throw std::invalid_argument("Expected exactly one FlatBuffer metadata value");
    if (value->mapping()) validate(value->mapping());
    else if (value->sequence()) validate(value->sequence());
    else validate(value->scalar());
}

void validate(const physicell_api::NumberMap* value)
{
    if (value->entries()) validate(value->entries());
}

void validate(const auto* table)
{
    using Traits = typename std::remove_cvref_t<decltype(*table)>::Traits;
    const auto check = [](auto field) {
        if (field) validate(field);
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (check(table->template get_field<I>()), ...);
    }(std::make_index_sequence<Traits::fields_number>{});
}

}

FlatBuffer_Model::FlatBuffer_Model(std::span<const std::uint8_t> buffer)
{
    if (buffer.empty() || buffer.size() >= FLATBUFFERS_MAX_BUFFER_SIZE)
        throw std::invalid_argument("Invalid FlatBuffer model size");
    if (buffer.size() < sizeof(flatbuffers::uoffset_t) + flatbuffers::kFileIdentifierLength ||
        !physicell_api::ModelBufferHasIdentifier(buffer.data()))
        throw std::invalid_argument(
            "Unsupported FlatBuffer configuration. This runtime requires PCM2.");
    flatbuffers::Verifier verifier(buffer.data(), buffer.size());
    if (!physicell_api::VerifyModelBuffer(verifier))
        throw std::invalid_argument("Invalid or truncated FlatBuffer model");
    const auto* model = physicell_api::GetModel(buffer.data());
    validate(model);
    model->UnPackTo(&model_);
    validate_authoring(model_, Authoring_Check{});

}

}
