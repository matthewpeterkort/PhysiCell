#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/device/index.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell::chemistry_input
{
Molecular_Checkpoint_Config read_checkpoint(Config_Node node)
{
    keys(node, {"phase", "next_phase", "activity", "pause_mM", "resume_mM", "commit_mM", "mode"});
    const auto mode = name(node, "mode");
    node.require("phase");
    node.require("next_phase");
    node.require("pause_mM");
    Molecular_Checkpoint_Config result{
        integer(node, "phase", 0, 255), integer(node, "next_phase", 0, 255), name(node, "activity"),
        number(node, "pause_mM"), number(node, "resume_mM"), number(node, "commit_mM"), mode == "molecular"};
    if ((!result.molecular && mode != "gated_clock") || result.phase == result.next_phase ||
        !(BioFVM::real(result.pause) < BioFVM::real(result.resume) && result.resume <= result.commit))
        throw std::invalid_argument("Invalid molecular checkpoint mode, phase or activity thresholds");
    return result;
}
}
