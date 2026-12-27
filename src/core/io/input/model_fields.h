#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace PhysiCell {

// Generated visitors select fields according to their schema attributes.
struct Authoring_Check
{
    void nonempty(const std::string& path, std::string_view value) const
    {
        if (value.empty())
            throw std::invalid_argument(path + ": expected a nonempty label");
    }

    void identifier(const std::string& path, std::string_view value) const
    {
        bool separator = true;
        for (char c : value)
        {
            if (c >= 'a' && c <= 'z') separator = false;
            else if (c >= '0' && c <= '9') separator = false;
            else if (c == '_' && !separator) separator = true;
            else throw std::invalid_argument(path + ": invalid identifier " + std::string(value));
        }
        if (separator || value.front() < 'a' || value.front() > 'z')
            throw std::invalid_argument(path + ": expected lowercase snake_case identifier " + std::string(value));
    }

    void length(const std::string& path, std::size_t actual, std::size_t expected) const
    {
        if (actual != expected)
            throw std::invalid_argument(path + ": expected length " + std::to_string(expected));
    }

    template<class T>
    void keys(const std::string& path, const std::vector<std::unique_ptr<T>>& rows,
              std::string T::*member, bool unique) const
    {
        std::unordered_set<std::string_view> seen;
        for (const auto& row : rows)
            if (!row || ((*row).*member).empty() || (unique && !seen.insert((*row).*member).second))
                throw std::invalid_argument(path + ": missing or duplicate mapping key");
    }
};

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
