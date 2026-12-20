#include "simulation/cell/metabolism.h"
#include "simulation/population/phenotype/metabolic_fluxes.h"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace BioFVM;

namespace
{
void test_carbon_entry_reaction()
{
    const resident_carbon_entry_term terms[] = {{0, real(1)}, {1, real(6)}};
    const resident_carbon_entry_reaction glucose_to_storage{0, 1, 1, 1, real(2)};
    real amounts[] = {real(1), real(0)};
    const auto rate = carbon_entry_reaction_step(glucose_to_storage, terms, amounts, real(0.25));
    assert(rate == real(2));
    assert(amounts[0] == real(0.5));
    assert(amounts[1] == real(3));
    assert(carbon_entry_reaction_step(glucose_to_storage, terms, amounts, real(0.25)) == real(2));
    assert(amounts[0] == 0 && amounts[1] == real(6));
    assert(carbon_entry_reaction_step(glucose_to_storage, terms, amounts, real(0.25)) == 0);
    assert(amounts[1] == real(6));
    amounts[0] = real(1);
    const resident_carbon_entry_reaction disabled{0, 1, 1, 1, real(0)};
    assert(carbon_entry_reaction_step(disabled, terms, amounts, real(0.25)) == 0);
    const resident_carbon_entry_reaction large_request{0, 1, 1, 1, real(100)};
    const auto limited = carbon_entry_reaction_step(large_request, terms, amounts, real(0.25));
    assert(limited == real(4));
    assert(amounts[0] == 0 && amounts[1] == real(12));
}

void test_flux_rows()
{
    real rates[] = {1, 2, 3, 4, 5, 6};
    const metabolic_fluxes fluxes{rates, 2};
    const auto middle = fluxes.row(1);
    assert(middle[0] == 3 && middle[1] == 4);

    fluxes.clear(1);
    assert(middle[0] == 0 && middle[1] == 0);
    fluxes.relocate(2, 1);
    assert(middle[0] == 5 && middle[1] == 6);
    fluxes.clear(2);
    assert(fluxes.row(0)[0] == 1 && fluxes.row(0)[1] == 2);
    assert(middle[0] == 5 && middle[1] == 6);

    const metabolic_fluxes disabled{};
    disabled.clear(0);
    disabled.relocate(1, 0);
}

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
    test_flux_rows();
    test_carbon_entry_reaction();
    const michaelis_menten kinetics{4, 2};
    assert(kinetics.demand(0) == 0);
    assert(kinetics.demand(2) == 2);
    assert(kinetics.demand(6) == 3);
    assert(kinetics.demand(1e6) < 4);
    assert(kinetics.demand(2, 1) == kinetics.demand(2));
    const michaelis_menten responsive{4, 2, 12};
    const product_release lactate{0, 1, 2};
    assert(responsive.demand(2, real(0.5)) == 4);
    assert(responsive.demand(2, 1) == 6);
    assert(lactate.release(0, 1) == 0);
    assert(lactate.release(4, real(0.5)) == 6);
    assert(lactate.release(6, 1) == 12);
    const auto scarce = consume_nutrient(1, 2 + 6, real(0.5));
    assert(scarce.remaining == 0 && scarce.fraction == real(0.25));
    const auto fed = consume_nutrient(8, 2 + 6, real(0.5));
    assert(fed.remaining == 4 && fed.fraction == 1);
    assert(consume_nutrient(1, 0, 1).remaining == 1);
    assert(depletion_error(600) < 0.6 * depletion_error(300));
    assert(depletion_error(1200) < 5e-5);
    std::cout << "Saturable uptake, limited supply and timestep refinement passed\n";
}
