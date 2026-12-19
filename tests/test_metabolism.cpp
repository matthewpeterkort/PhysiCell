#include "simulation/cell/metabolism.h"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace BioFVM;

namespace
{
double depletion_error(int steps)
{
    const michaelis_menten glucose{real(4.272), real(0.092)};
    const real dt = real(300) / steps;
    real c = 1;
    for (int i = 0; i < steps; ++i)
        c = consume_nutrient(c, glucose.demand(c), dt / real(2000)).remaining;
    // Integrated Michaelis-Menten solution for one cell in 2 nL.
    return std::abs(1.0 - c - 0.092 * std::log(double(c)) - 4.272 * 300 / 2000);
}
}

int main()
{
    const michaelis_menten kinetics{4, 2};
    assert(kinetics.demand(0) == 0);
    assert(kinetics.demand(2) == 2);
    assert(kinetics.demand(6) == 3);
    assert(kinetics.demand(1e6) < 4);
    const auto scarce = consume_nutrient(1, 2 + 6, real(0.5));
    assert(scarce.remaining == 0 && scarce.fraction == real(0.25));
    const auto fed = consume_nutrient(8, 2 + 6, real(0.5));
    assert(fed.remaining == 4 && fed.fraction == 1);
    assert(consume_nutrient(1, 0, 1).remaining == 1);
    assert(depletion_error(600) < 0.6 * depletion_error(300));
    assert(depletion_error(1200) < 5e-5);
    std::cout << "Saturable uptake, limited supply and timestep refinement passed\n";
}
