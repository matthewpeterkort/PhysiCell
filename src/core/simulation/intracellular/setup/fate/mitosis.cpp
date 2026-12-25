#include "simulation/intracellular/setup/pack.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/constants.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/population/setup_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace PhysiCell::chemistry_setup
{
using namespace BioFVM;

mitosis_parameters pack_mitosis(chemistry_program& program, const Chemistry_Inputs& inputs,
                                    const Population_Setup& initial, const chemical_profile& profile)
{
    const auto& c = *inputs.chemistry.mitosis;
    const auto& s = inputs.chemistry.replication;
    if (!s || s->phase == 0 || c.phase < s->exit_phase || s->exit_phase != s->phase + 1 ||
        c.phase + 1 != inputs.phase_count || (inputs.chemistry.molecular_checkpoint &&
        inputs.chemistry.molecular_checkpoint->phase == c.phase))
        throw std::invalid_argument("Mitosis needs an ordered G1, S and final division phase with its own gate");
    mitosis_parameters p;
    p.phase = inputs.phase(c.phase);
    p.g1 = inputs.live_phase;
    for (unsigned int i = 0; i <= c.phase; ++i)
    {
        const auto& phase = initial.phases[p.g1 + i].cycle;
        const int destination = i == c.phase ? 0 : static_cast<int>(i + 1);
        if (phase.end_link != phase.first_link + 1 || phase.divide != (i == c.phase) ||
            phase.remove || initial.links[phase.first_link].destination != destination)
            throw std::invalid_argument("Mitosis requires one ordered cycle with a single final division exit to G1");
    }
    p.link = initial.phases[p.phase].cycle.first_link;
    p.g1_link = initial.phases[p.g1].cycle.first_link;
    p.reference_units = c.reference_units;
    p.attachment = real(c.attachment_per_min);
    p.detachment = real(c.detachment_per_min);
    p.merotely = real(c.merotelic_probability);
    p.correction = real(c.correction_per_min);
    p.nondisjunction = real(c.nondisjunction_probability);
    p.daughter_gain = real(c.daughter_gain_probability);
    p.failure = real(c.cytokinesis_failure_probability);
    p.attachment_regulators = inputs.pack(program, c.attachment_regulators);
    p.merotely_regulators = inputs.pack(program, c.merotely_regulators);
    p.correction_regulators = inputs.pack(program, c.correction_regulators);
    p.failure_regulators = inputs.pack(program, c.failure_regulators);
    if (!c.cyclin.empty())
    {
        p.cyclin_column = program.species[profile.species_first + inputs.internal(c.cyclin)].column;
        p.slip_below = real(c.slip_below_mM);
    }
    return p;
}
}
