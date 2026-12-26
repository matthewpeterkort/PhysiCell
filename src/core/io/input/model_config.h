#pragma once

#include "physicell_api/model_generated.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace PhysiCell {

std::pair<std::string, std::string> model_location(const std::string& path);

class Model_Config
{
public:
    explicit Model_Config(const std::string& path, std::string_view record = {});
    const physicell_api::ModelT& object() const { return model_; }
    void resolve_input_paths(const std::string& source_path);

private:
    physicell_api::ModelT model_;
};

class FlatBuffer_Model
{
public:
    explicit FlatBuffer_Model(std::span<const std::uint8_t> buffer);
    const physicell_api::ModelT& object() const { return model_; }

private:
    physicell_api::ModelT model_;
};

}
