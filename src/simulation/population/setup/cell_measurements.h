#pragma once

#include "simulation/population/lifecycle/seeding/initial_measurement.h"

#include <span>
#include <string_view>
#include <vector>

namespace PhysiCell
{
class Cell_Definition;
class Cycle;

bool initial_targets_doubled(Cycle& cycle, int phase);

void append_measurement(std::vector<BioFVM::initial_measurement>& values, Cell_Definition& definition,
                        std::size_t row, std::string_view label, double value);
void validate_measurements(std::span<const BioFVM::initial_measurement> row, Cell_Definition& definition,
                           unsigned int phase, double depth_um);
}
