#pragma once

#include "simulation/cell/types.h"
#include "extensions/plan.h"

#include <string_view>
#include <vector>

namespace BioFVM::extensions { struct Inputs; }

namespace BioFVM::extensions::glioblastoma
{
struct Tumor
{
    unsigned int type, oxygen, stimulant, oncoprotein, apoptosis, necrosis;
    real proliferation_threshold, proliferation_saturation;
    real necrosis_threshold, necrosis_max, necrosis_rate;
    real oncoprotein_default, secretion, break_distance;
    bool deterministic_necrosis, defer_exchange_after_kill;
};

struct Car
{
    int antigen = -1;
    real antigen_default, threshold, saturation;
    real min_distance, max_distance, attach_rate, kill_rate, lifetime;
    unsigned int max_motile_occupancy = 0;
    direction_distribution directions = direction_distribution::uniform_sphere;
};

struct Model
{
    static constexpr std::string_view name = "glioblastoma";
    static Model configure(const Inputs&, Requirements&);
    struct Device;

    Tumor tumor{};
    std::vector<Car> cars;
};
}
