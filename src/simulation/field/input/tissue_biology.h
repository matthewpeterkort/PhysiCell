#pragma once

#include "simulation/field/host/vascular_supply.h"

#include <filesystem>
#include <optional>
#include <functional>

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
class Config_Node;
struct PhysiCell_Settings;
std::optional<BioFVM::Vascular_Supply> configure_tissue_biology(
    Config_Node model, BioFVM::Microenvironment& field, PhysiCell_Settings& settings,
    const std::function<void(const std::filesystem::path&)>& before_read);
}
