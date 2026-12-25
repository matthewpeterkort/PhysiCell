#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

struct yaml_document_s;

namespace PhysiCell {

std::pair<std::string, std::string> model_location(const std::string& path);

using Config_Scalar = std::variant<const double*, const std::int64_t*, const std::uint32_t*,
                                   const bool*, const std::string*>;
using Config_Values = std::unordered_map<int, Config_Scalar>;

class Config_Node
{
public:
    Config_Node() = default;
    explicit operator bool() const { return index_ != 0; }

    enum class Kind { scalar, sequence, mapping };
    Config_Node get(std::string_view key) const;
    Config_Node require(std::string_view key) const;
    void check_keys(std::span<const char* const> allowed, std::string_view section,
                    std::string_view context = {}) const;
    std::vector<Config_Node> items() const;
    std::vector<std::pair<std::string, Config_Node>> members() const;

    const char* as_string(const char* fallback = "") const;
    double as_double(double fallback = 0.0) const;
    int as_int(int fallback = 0) const;
    std::size_t as_size(std::size_t fallback = 0) const;
    bool as_bool(bool fallback = false) const;

private:
    friend class Config_File;
    friend class Model_Config;
    friend class Model_Reader;
    Kind kind() const;
    Config_Node(yaml_document_s* document, int index, const Config_Values* values = nullptr)
        : document_(document), index_(index), values_(values) {}

    template<class T>
    const T* value() const
    {
        if (!values_) return nullptr;
        const auto it = values_->find(index_);
        if (it == values_->end()) return nullptr;
        const auto ptr = std::get_if<const T*>(&it->second);
        return ptr ? *ptr : nullptr;
    }

    std::string location() const;

    yaml_document_s* document_ = nullptr;
    int index_ = 0;
    const Config_Values* values_ = nullptr;
};

class Config_File
{
public:
    explicit Config_File(const std::string& path);
    ~Config_File();

    Config_Node root(std::string_view record = {}) const;

private:
    struct Document;
    std::unique_ptr<Document> document_;
};

}
