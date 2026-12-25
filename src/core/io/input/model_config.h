#pragma once

#include "io/input/yaml_config.h"

namespace physicell_api { struct ModelT; }

namespace PhysiCell {

// The caller keeps the YAML document alive for source locations, explicit empty collections,
// unknown keys and the original spelling of values read as more than one type.
class Model_Config
{
public:
    explicit Model_Config(Config_Node source);
    explicit Model_Config(std::span<const std::uint8_t> buffer);
    ~Model_Config();
    Config_Node root() const { return root_; }
    const physicell_api::ModelT& object() const { return *model_; }

private:
    void bind(Config_Node source);
    std::unique_ptr<physicell_api::ModelT> model_;
    Config_Values values_;
    std::unique_ptr<Binary_Node> binary_;
    Config_Node root_;
};

}
