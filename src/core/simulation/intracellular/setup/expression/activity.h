#pragma once

#include "physicell_api/expression.pb.h"
#include "simulation/cell/expression/parameters.h"

namespace PhysiCell::chemistry_setup
{
inline void pack_translation_activity(BioFVM::production_variation_parameters& variation,
                                      const physicell::config::v1::TranslationActivity& activity)
{
    using physicell::config::v1::TranslationActivity;
    using BioFVM::production_initial_state;
    using BioFVM::production_daughter_state;

    variation.activity = true;
    variation.on_rate = BioFVM::real(activity.on_rate_per_min());
    variation.off_rate = BioFVM::real(activity.off_rate_per_min());
    variation.initial = activity.initial() == TranslationActivity::INITIAL_ON ? production_initial_state::on :
        activity.initial() == TranslationActivity::INITIAL_STATIONARY ? production_initial_state::stationary :
        production_initial_state::off;
    variation.daughter = activity.daughter() == TranslationActivity::DAUGHTER_STATIONARY ?
        production_daughter_state::stationary : production_daughter_state::inherit;
}
}
