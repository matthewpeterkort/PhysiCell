#include "io/input/model_fields.h"
#include "physicell_api/chemistry_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <stdexcept>

namespace PhysiCell::chemistry_input
{
Molecular_Checkpoint_Config read_checkpoint(const physicell_api::MolecularCheckpointT& node)
{
    const auto mode = name(node.mode, "mode");
    required(node.phase, "phase");
    required(node.next_phase, "next_phase");
    Molecular_Checkpoint_Config result{
        integer(node.phase, "phase", 0, 255), integer(node.next_phase, "next_phase", 0, 255), name(node.activity, "activity"),
        required_rate(node.pause_mM, "pause_mM"), number(node.resume_mM, "resume_mM"), number(node.commit_mM, "commit_mM"), mode == "molecular"};
    if ((!result.molecular && mode != "gated_clock") || result.phase == result.next_phase ||
        !(BioFVM::real(result.pause) < BioFVM::real(result.resume) && result.resume <= result.commit))
        throw std::invalid_argument("Invalid molecular checkpoint mode, phase or activity thresholds");
    return result;
}
}
