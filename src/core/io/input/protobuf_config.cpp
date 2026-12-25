#include "io/input/protobuf_config.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/primitives/quantities/molecules.h"

#include <google/protobuf/json/json.h>
#include <google/protobuf/struct.pb.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
namespace
{
namespace config = physicell::config::v1;
using google::protobuf::Message;
using Field = google::protobuf::FieldDescriptor;

void read_open(Config_Node node, config::YamlValue& value)
{
    if (node.is_null())
        value.set_null_value(true);
    else if (node.is_mapping())
    {
        auto& fields = *value.mutable_object()->mutable_fields();
        for (const auto& [key, child] : node.members())
            read_open(child, fields[key]);
    }
    else if (node.is_sequence())
    {
        auto* list = value.mutable_list();
        for (const auto child : node.items())
            read_open(child, *list->add_values());
    }
    else
        value.set_text(node.as_string());
}

void read_record(Config_Node node, Message& output, const std::string& path);

std::string policy_name(const Field* field, const google::protobuf::EnumValueDescriptor* entry)
{
    if (!entry || entry->number() <= 0)
        throw std::invalid_argument("Unspecified configuration policy");
    std::string spelling(entry->name().substr(field->name().size() + 1));
    std::ranges::transform(spelling, spelling.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    });
    return spelling;
}

void read_item(Config_Node node, Message& output, const Field* field, const std::string& path)
{
    const auto* reflection = output.GetReflection();
    const bool repeated = field->is_repeated();
    switch (field->cpp_type())
    {
    case Field::CPPTYPE_MESSAGE:
    {
        auto* child = repeated ? reflection->AddMessage(&output, field) : reflection->MutableMessage(&output, field);
        read_record(node, *child, path);
        break;
    }
    case Field::CPPTYPE_STRING:
        if (repeated) reflection->AddString(&output, field, node.as_string());
        else reflection->SetString(&output, field, node.as_string());
        break;
    case Field::CPPTYPE_DOUBLE:
        if (repeated) reflection->AddDouble(&output, field, node.as_double());
        else reflection->SetDouble(&output, field, node.as_double());
        break;
    case Field::CPPTYPE_INT64:
    {
        std::string_view text = node.as_string();
        if (text.starts_with('+')) text.remove_prefix(1);
        std::int64_t value{};
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size())
            throw std::invalid_argument(node.location() + ": expected an integer for " + path);
        if (repeated) reflection->AddInt64(&output, field, value);
        else reflection->SetInt64(&output, field, value);
        break;
    }
    case Field::CPPTYPE_UINT32:
    {
        const auto value = node.as_size();
        if (!std::in_range<std::uint32_t>(value))
            throw std::invalid_argument(node.location() + ": integer overflow for " + path);
        if (repeated) reflection->AddUInt32(&output, field, value);
        else reflection->SetUInt32(&output, field, value);
        break;
    }
    case Field::CPPTYPE_BOOL:
        if (repeated) reflection->AddBool(&output, field, node.as_bool());
        else reflection->SetBool(&output, field, node.as_bool());
        break;
    case Field::CPPTYPE_ENUM:
    {
        const auto* policy = field->enum_type();
        for (int i = 1; i < policy->value_count(); ++i)
        {
            const auto* entry = policy->value(i);
            if (policy_name(field, entry) == node.as_string())
            {
                if (repeated) reflection->AddEnum(&output, field, entry);
                else reflection->SetEnum(&output, field, entry);
                return;
            }
        }
        throw std::invalid_argument(node.location() + ": invalid policy for " + path);
    }
    default:
        throw std::logic_error("Unsupported configuration type for " + path);
    }
}

void read_field(Config_Node input, Message& output, const Field* field, const std::string& path)
{
    if (field->is_map())
    {
        for (const auto& [key, value] : input.members())
        {
            auto* entry = output.GetReflection()->AddMessage(&output, field);
            entry->GetReflection()->SetString(entry, field->message_type()->map_key(), key);
            read_item(value, *entry, field->message_type()->map_value(), path + "." + key);
        }
    }
    else if (field->is_repeated())
    {
        std::size_t index = 0;
        for (const auto item : input.items())
            read_item(item, output, field, path + "[" + std::to_string(index++) + "]");
    }
    else
        read_item(input, output, field, path);
}

// A homogeneous collection with an unresolved element must stay together so
// that a later substitution cannot change its order or drop sibling values.
bool partial_value(Config_Node node, const Field* field)
{
    if (node.is_null()) return true;
    if (field->is_map())
    {
        const auto* value = field->message_type()->map_value();
        if (value->message_type() && !value->message_type()->options().GetExtension(config::dictionary))
            return false;
        for (const auto& [key, child] : node.members())
            if (partial_value(child, value)) return true;
        return false;
    }
    if (const auto* message = field->message_type())
    {
        if (message->options().GetExtension(config::sequence) || message->options().GetExtension(config::dictionary))
        {
            if (field->is_repeated())
                return std::ranges::any_of(node.items(), [&](Config_Node item) {
                    return partial_value(item, message->field(0));
                });
            return partial_value(node, message->field(0));
        }
        return false;
    }
    const auto unresolved = [](Config_Node item) {
        if (item.is_null()) return true;
        if (!item.is_mapping() || !item.get("parameter") || !item.get("units")) return false;
        item.check_record("Parameter", "parameter");
        return true;
    };
    if (field->is_repeated())
        return std::ranges::any_of(node.items(), unresolved);
    return unresolved(node);
}

void read_record(Config_Node node, Message& output, const std::string& path)
{
    const auto* descriptor = output.GetDescriptor();
    if (descriptor == config::YamlValue::descriptor())
    {
        read_open(node, static_cast<config::YamlValue&>(output));
        return;
    }
    if (descriptor == config::YamlObject::descriptor())
    {
        auto& fields = *static_cast<config::YamlObject&>(output).mutable_fields();
        for (const auto& [key, child] : node.members())
            read_open(child, fields[key]);
        return;
    }
    const auto& options = descriptor->options();
    if (options.GetExtension(config::sequence) || options.GetExtension(config::dictionary))
    {
        read_field(node, output, descriptor->FindFieldByName("values"), path);
        return;
    }

    const auto metadata = [&]() -> config::YamlFields& {
        const auto* field = descriptor->FindFieldByName("yaml_fields");
        return static_cast<config::YamlFields&>(*output.GetReflection()->MutableMessage(&output, field));
    };
    std::vector<std::string> empty;
    for (const auto& [key, child] : node.members())
    {
        const auto* field = descriptor->FindFieldByName(key);
        if (!field || key == "yaml_fields")
        {
            auto label = options.GetExtension(config::section);
            if (label.empty()) label = descriptor->name();
            throw std::invalid_argument(child.location() + ": Unknown " + label + " setting " + key + " in " + path);
        }
        if (partial_value(child, field))
        {
            read_open(child, (*metadata().mutable_overrides())[key]);
            continue;
        }
        read_field(child, output, field, path + "." + key);
        if (field->is_repeated() && !output.GetReflection()->FieldSize(output, field))
            empty.push_back(key);
    }
    if (!empty.empty())
    {
        std::ranges::sort(empty);
        for (const auto& key : empty) metadata().add_empty(key);
    }
}

// JSON flow style is valid YAML. Use Value only for rendering, retaining large
// integers as decimal strings and restoring the external policy spellings.
using google::protobuf::Value;

Value render_record(const Message& message);

Value render_item(const Message& message, const Field* field, int index = -1)
{
    Value result;
    const auto* reader = message.GetReflection();
    switch (field->cpp_type())
    {
    case Field::CPPTYPE_MESSAGE:
        return render_record(index < 0 ? reader->GetMessage(message, field)
                                       : reader->GetRepeatedMessage(message, field, index));
    case Field::CPPTYPE_DOUBLE:
        result.set_number_value(index < 0 ? reader->GetDouble(message, field)
                                           : reader->GetRepeatedDouble(message, field, index));
        break;
    case Field::CPPTYPE_STRING:
        result.set_string_value(index < 0 ? reader->GetString(message, field)
                                           : reader->GetRepeatedString(message, field, index));
        break;
    case Field::CPPTYPE_BOOL:
        result.set_bool_value(reader->GetBool(message, field));
        break;
    case Field::CPPTYPE_INT64:
        result.set_string_value(std::to_string(reader->GetInt64(message, field)));
        break;
    case Field::CPPTYPE_UINT64:
        result.set_string_value(std::to_string(reader->GetUInt64(message, field)));
        break;
    case Field::CPPTYPE_UINT32:
        result.set_number_value(reader->GetUInt32(message, field));
        break;
    case Field::CPPTYPE_ENUM:
        result.set_string_value(policy_name(field, field->enum_type()->FindValueByNumber(
            reader->GetEnumValue(message, field))));
        break;
    default:
        throw std::logic_error("Unsupported configuration type");
    }
    return result;
}

Value render_field(const Message& message, const Field* field)
{
    if (!field->is_repeated()) return render_item(message, field);
    Value result;
    const auto* reader = message.GetReflection();
    const int count = reader->FieldSize(message, field);
    if (field->is_map())
    {
        auto& fields = *result.mutable_struct_value()->mutable_fields();
        for (int i = 0; i < count; ++i)
        {
            const auto& entry = reader->GetRepeatedMessage(message, field, i);
            const auto key = entry.GetReflection()->GetString(entry, field->message_type()->map_key());
            fields[key] = render_item(entry, field->message_type()->map_value());
        }
    }
    else
    {
        auto* list = result.mutable_list_value();
        for (int i = 0; i < count; ++i)
            *list->add_values() = render_item(message, field, i);
    }
    return result;
}

Value render_record(const Message& message)
{
    const auto* descriptor = message.GetDescriptor();
    const auto& options = descriptor->options();
    if (options.GetExtension(config::sequence) || options.GetExtension(config::dictionary) ||
        descriptor == config::YamlObject::descriptor() || descriptor == config::YamlList::descriptor())
        return render_field(message, descriptor->field(0));

    std::vector<const Field*> present;
    message.GetReflection()->ListFields(message, &present);
    Value result;
    if (descriptor == config::YamlValue::descriptor())
    {
        if (present.empty() || present.front()->name() == "null_value")
            result.set_null_value(google::protobuf::NULL_VALUE);
        else
            return render_item(message, present.front());
        return result;
    }

    auto& fields = *result.mutable_struct_value()->mutable_fields();
    for (const auto* field : present)
    {
        if (field->name() == "yaml_fields")
        {
            const auto& inputs = static_cast<const config::YamlFields&>(
                message.GetReflection()->GetMessage(message, field));
            for (const auto& key : inputs.empty())
            {
                const auto* collection = descriptor->FindFieldByName(key);
                if (!collection || !collection->is_repeated())
                    throw std::invalid_argument("Unknown collection " + key);
                fields[key] = render_field(message, collection);
            }
            for (const auto& [key, value] : inputs.overrides())
            {
                if (key == "yaml_fields" || !descriptor->FindFieldByName(key))
                    throw std::invalid_argument("Unknown setting " + key);
                if (!fields.contains(key)) fields[key] = render_record(value);
            }
        }
        else
            fields[field->name()] = render_field(message, field);
    }
    return result;
}
}

std::string config_yaml(const Message& message)
{
    std::string yaml;
    const auto status = google::protobuf::json::MessageToJsonString(render_record(message), &yaml);
    if (!status.ok()) throw std::invalid_argument(status.ToString());
    return yaml;
}

Config_Node read_config_message(Config_Node input, Message& output)
{
    const auto* descriptor = output.GetDescriptor();
    if (!descriptor->FindFieldByName("yaml_fields") ||
        google::protobuf::MessageFactory::generated_factory()->GetPrototype(descriptor) == nullptr)
        throw std::invalid_argument("Expected a generated configuration record");
    output.Clear();
    read_record(input, output, std::string(descriptor->name()));
    input.message_ = &output;
    input.field_ = nullptr;
    return input;
}

void Config_Node::check_record(std::string_view record, std::string_view section, std::string_view context) const
{
    if (!*this) return;
    if (message_ && message_->GetDescriptor()->name() == record) return;
    const auto* descriptor = google::protobuf::DescriptorPool::generated_pool()->FindMessageTypeByName(
        "physicell.config.v1." + std::string(record));
    if (!descriptor) throw std::logic_error("Unknown configuration message " + std::string(record));
    for (const auto& [key, value] : members())
    {
        if (key != "yaml_fields" && descriptor->FindFieldByName(key)) continue;
        auto message = value.location() + ": Unknown " + std::string(section) + " setting " + key;
        if (!context.empty()) message += " for " + std::string(context);
        throw std::invalid_argument(message);
    }
}
}

namespace PhysiCell::chemistry_input
{
using physicell::config::v1::CountedProtein;
using physicell::config::v1::TranslationActivity;

TranslationActivity read_translation_activity(Config_Node node, const std::string& protein)
{
    node.check_record("TranslationActivity", "translation activity");
    TranslationActivity activity;
    if (node.get("on_rate_per_min"))
        activity.set_on_rate_per_min(number(node, "on_rate_per_min"));
    if (node.get("off_rate_per_min"))
        activity.set_off_rate_per_min(number(node, "off_rate_per_min"));

    const auto initial = name(node, "initial");
    const auto daughter = name(node, "daughter");
    if (initial == "on")
        activity.set_initial(TranslationActivity::INITIAL_ON);
    else if (initial == "off")
        activity.set_initial(TranslationActivity::INITIAL_OFF);
    else if (initial == "stationary")
        activity.set_initial(TranslationActivity::INITIAL_STATIONARY);
    if (daughter == "inherit")
        activity.set_daughter(TranslationActivity::DAUGHTER_INHERIT);
    else if (daughter == "stationary")
        activity.set_daughter(TranslationActivity::DAUGHTER_STATIONARY);

    if (!activity.has_initial() || !activity.has_daughter() ||
        !activity.has_on_rate_per_min() || !activity.has_off_rate_per_min() ||
        activity.on_rate_per_min() <= 0 || activity.off_rate_per_min() <= 0)
        throw std::invalid_argument("Invalid translation_activity settings for " + protein);
    return activity;
}

CountedProtein read_counted_protein(Config_Node node)
{
    node.check_record("CountedProtein", "counted protein");
    node.require("initial_molecules");
    CountedProtein counted;
    counted.set_initial_molecules(integer(node, "initial_molecules", 0, BioFVM::primitives::maximum_counted_molecules));
    return counted;
}
}
