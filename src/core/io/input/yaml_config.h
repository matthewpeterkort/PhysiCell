#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct yaml_document_s;
namespace google::protobuf {
class Message;
class FieldDescriptor;
}

namespace PhysiCell {

std::pair<std::string, std::string> model_location(const std::string& path);

class Config_Node
{
public:
    Config_Node() = default;
    explicit operator bool() const { return index_ != 0; }

    Config_Node get(std::string_view key) const;
    Config_Node require(std::string_view key) const;
    void check_record(std::string_view record, std::string_view section,
                      std::string_view context = {}) const;
    std::vector<Config_Node> items() const;
    std::vector<std::pair<std::string, Config_Node>> members() const;

    const char* as_string(const char* fallback = "") const;
    double as_double(double fallback = 0.0) const;
    int as_int(int fallback = 0) const;
    std::size_t as_size(std::size_t fallback = 0) const;
    bool as_bool(bool fallback = false) const;

    std::string location() const;
    bool is_mapping() const;
    bool is_sequence() const;
    bool is_null() const;

private:
    friend Config_Node read_config_message(Config_Node, google::protobuf::Message&);
    friend class Config_File;
    Config_Node(yaml_document_s* document, int index) : document_(document), index_(index) {}
    const google::protobuf::Message* message_ = nullptr;
    const google::protobuf::FieldDescriptor* field_ = nullptr;
    yaml_document_s* document_ = nullptr;
    int index_ = 0;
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
