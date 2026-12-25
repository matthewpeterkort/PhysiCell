#include "settings.h"
#include "io/input/yaml_config.h"
#include "physicell_api/model_generated.h"

#include <stdexcept>

namespace PhysiCell
{
void configure_schedule(Config_Node root, PhysiCell_Settings& settings)
{
    root.check_keys(physicell_api::Model::Traits::field_names, "model");
    const auto overall = root.require("overall");
    overall.check_keys(physicell_api::Overall::Traits::field_names, "overall");
    settings.max_time = overall.require("max_time").as_double();
    settings.time_units = overall.get("time_units").as_string();
    settings.space_units = overall.get("space_units").as_string();
    auto& dt = settings.time_steps;
    dt.diffusion = overall.get("dt_diffusion").as_double(dt.diffusion);
    dt.mechanics = overall.get("dt_mechanics").as_double(dt.mechanics);
    dt.phenotype = overall.get("dt_phenotype").as_double(dt.phenotype);

    const auto save = root.get("save");
    const auto full = save.get("full_data");
    save.check_keys(physicell_api::Save::Traits::field_names, "save");
    full.check_keys(physicell_api::FullData::Traits::field_names, "save.full_data");
    settings.folder = save.get("folder").as_string("output");
    settings.full_save_interval = full.get("interval").as_double(settings.full_save_interval);
    settings.enable_full_saves = full.get("enable").as_bool();

    if (const auto columns = full.get("flux_columns"))
    {
        auto& names = settings.flux_columns.emplace();
        for (const auto entry : columns.items())
            names.emplace_back(entry.as_string());
    }

    // Scalar conversion has already rejected non-finite numbers.
    if (dt.diffusion <= 0 || dt.mechanics <= 0 || dt.phenotype <= 0 || settings.max_time < 0)
        throw std::invalid_argument("Invalid simulation time, step, or snapshot interval");
}
}
