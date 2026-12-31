#include "config_resolution.h"
#include "physicell_api/yaml_generated.h"

#include <unordered_map>

namespace PhysiCell {

namespace {

std::string target_value(const physicell_api::BehaviorT& row)
{
    const auto field = physicell_api::selector_target(row);
    const auto count = !row.substrate.empty() + !row.cell.empty() + !row.custom.empty();
    if (row.phase)
    {
        if (field != "phase" || count || *row.phase < 0)
            throw std::invalid_argument("Invalid phase target for " + row.kind);
        return std::to_string(*row.phase);
    }
    if (field.empty() && count == 0)
        return {};
    if (count == 1)
    {
        if (field == "substrate" && !row.substrate.empty()) return row.substrate;
        if (field == "cell" && !row.cell.empty()) return row.cell;
        if (field == "custom" && !row.custom.empty()) return row.custom;
    }
    throw std::invalid_argument("Invalid rule selector target for " + row.kind);
}

}

std::string native_selector(const physicell_api::BehaviorT& row)
{
    static const std::unordered_map<std::string, std::string> names{
        {"secretion", "@ secretion"}, {"secretion_target", "@ secretion target"}, {"uptake", "@ uptake"},
        {"export_rate", "@ export"}, {"chemotaxis", "chemotactic sensitivity to @"},
        {"attack", "attack @"}, {"transformation", "transform to @"},
        {"adhesion_affinity", "adhesive affinity to @"}, {"live_phagocytosis", "phagocytose @"},
        {"fusion", "fuse to @"}, {"asymmetric_division", "asymmetric division to @"},
        {"immunogenicity", "immunogenicity to @"}, {"custom", "custom:@"},
        {"cycle_exit", "exit from cycle phase @"}, {"cycle_entry", "cycle entry"},
        {"apoptosis", "apoptosis"}, {"necrosis", "necrosis"},
        {"migration_speed", "migration speed"}, {"migration_bias", "migration bias"},
        {"migration_speed_fraction", "migration speed fraction"},
        {"persistence_time", "migration persistence time"}, {"movable", "is_movable"},
        {"contractile_strain", "contractile strain"},
        {"cortical_tension_pn", "cortical tension"},
        {"active_area_tension_pn_per_um", "active area tension"},
        {"fiber_alignment_fraction", "fiber alignment fraction"},
        {"damage_rate", "damage rate"}, {"damage_repair_rate", "damage repair rate"},
        {"adhesion", "cell-cell adhesion"}, {"spring_elasticity", "cell-cell adhesion elastic constant"},
        {"adhesion_distance", "relative maximum adhesion distance"}, {"repulsion", "cell-cell repulsion"},
        {"basement_adhesion", "cell-BM adhesion"}, {"basement_repulsion", "cell-BM repulsion"},
        {"apoptotic_phagocytosis", "phagocytose apoptotic cell"}, {"necrotic_phagocytosis", "phagocytose necrotic cell"},
        {"other_dead_phagocytosis", "phagocytose other dead cell"},
        {"attachment_rate", "cell attachment rate"}, {"detachment_rate", "cell detachment rate"},
        {"max_attachments", "maximum number of cell attachments"},
        {"volume", "volume"}, {"attack_damage", "attack damage rate"}, {"attack_duration", "attack duration"},
    };
    auto found = names.find(row.kind);
    if (found == names.end())
        throw std::invalid_argument("Unknown rule behavior selector " + row.kind);
    auto label = found->second;
    const auto target = target_value(row);
    if (const auto marker = label.find('@'); marker != label.npos)
        label.replace(marker, 1, target);
    return label;
}

}
