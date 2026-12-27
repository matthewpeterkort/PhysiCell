#pragma once

#include "physicell_api/model_generated.h"

#include <algorithm>
#include <stdexcept>

namespace PhysiCell {

std::string native_selector(const physicell_api::BehaviorT& row);

void lower_native_names(physicell_api::ModelT& model);

inline const physicell_api::CellTraitsT* cell_profile(const physicell_api::ModelT& model,
                                                     const physicell_api::CellT& cell)
{
    if (!cell.has_profile())
        return nullptr;
    const auto profile = std::ranges::find_if(model.cell_profiles, [&](const auto& candidate) {
        return candidate->name == cell.profile;
    });
    if (profile == model.cell_profiles.end())
        throw std::invalid_argument("cells." + cell.name + ".profile names an unknown profile: " + cell.profile);
    return (*profile)->traits.get();
}

}
