#pragma once

#include "../../cell.h"

#include <vector>

namespace BioFVM
{
struct glioblastoma_tumor
{
    unsigned int type, oxygen, stimulant, oncoprotein, apoptosis, necrosis;
    real proliferation_threshold, proliferation_saturation;
    real necrosis_threshold, necrosis_max, necrosis_rate;
    real oncoprotein_default, secretion, break_distance;
    bool deterministic_necrosis, defer_exchange_after_kill;
};

struct glioblastoma_car
{
    int antigen = -1;
    real antigen_default, threshold, saturation;
    real min_distance, max_distance, attach_rate, kill_rate, lifetime;
    unsigned int max_motile_occupancy = 0;
    direction_distribution directions = direction_distribution::uniform_sphere;
};

struct glioblastoma_model
{
    glioblastoma_tumor tumor{};
    std::vector<glioblastoma_car> cars;

    explicit operator bool() const { return !cars.empty(); }
};
}
