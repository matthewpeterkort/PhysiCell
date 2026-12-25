#pragma once

#include "simulation/primitives/allocation/supply.h"
#include "simulation/cell/metabolism/parameters.h"
#include <cmath>

namespace BioFVM
{
using primitives::membrane_flux_eval;
using primitives::membrane_exchange_step;
using primitives::carrier_exchange_step;
using primitives::direct_uptake_step;
using primitives::consume_nutrient;
using primitives::nutrient_balance;
}
