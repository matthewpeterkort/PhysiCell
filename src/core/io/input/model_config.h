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
    ~Model_Config();
    Config_Node root() const { return root_; }
    const physicell_api::ModelT& object() const { return *model_; }

private:
    std::unique_ptr<physicell_api::ModelT> model_;
    Config_Values values_;
    Config_Node root_;
};

}
