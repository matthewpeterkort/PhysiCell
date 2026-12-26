#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace PhysiCell {

template<class T>
using Model_List = std::vector<std::unique_ptr<T>>;

template<class T>
const T& or_empty(const std::unique_ptr<T>& field)
{
    static const T empty{};
    return field ? *field : empty;
}

template<class T>
const T& required(const T& field, const char* key)
{
    if (field.empty())
        throw std::invalid_argument(std::string("missing required field ") + key);
    return field;
}

template<class T>
const T& required(const std::unique_ptr<T>& field, const char* key)
{
    if (!field)
        throw std::invalid_argument(std::string("missing required field ") + key);
    return *field;
}

template<class T>
T required(std::optional<T> field, const char* key)
{
    if (!field)
        throw std::invalid_argument(std::string("missing required field ") + key);
    return *field;
}

template<class T = int>
T checked_integer(std::int64_t value)
{
    if (!std::in_range<T>(value))
        throw std::invalid_argument("Integer outside supported range");
    return static_cast<T>(value);
}

inline bool parse_flag(std::string_view text)
{
    if (text == "true" || text == "True" || text == "TRUE") return true;
    if (text == "false" || text == "False" || text == "FALSE") return false;
    throw std::invalid_argument("Expected true or false");
}

template<class T = double>
T parse_number(std::string_view text)
{
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw std::invalid_argument("Invalid numeric value " + std::string(text));
    return value;
}

}
