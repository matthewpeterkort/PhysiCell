#include "physicell_api/replication_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/device/index.h"

#include <cmath>
#include <stdexcept>

namespace PhysiCell::chemistry_input
{
Replication_Config read_replication(Config_Node node)
{
    node.check_keys(physicell_api::Replication::Traits::field_names, "replication");
    Replication_Config result;
    result.phase = integer(node, "phase", 0, 255);
    result.exit_phase = integer(node, "exit_phase", 0, 255);
    result.nucleotide = name(node, "nucleotide");
    result.analog = node.get("analog").as_string();
    result.target = number(node, "target_fmol");
    result.rate = number(node, "rate_fmol_per_min");
    result.analog_weight = number(node, "analog_weight", result.analog.empty() ? 0 : 1);
    result.stress_per_fmol = number(node, "stress_per_fmol");
    result.shortage_stress_per_fmol = number(node, "shortage_stress_per_fmol");
    result.repair_rate = number(node, "repair_per_min");
    result.arrest_threshold = number(node, "arrest_threshold");
    result.recovery_threshold = number(node, "recovery_threshold", result.arrest_threshold);
    result.death_rate_per_stress = number(node, "death_rate_per_stress");
    result.initial_progress = number(node, "initial_progress");
    result.initial_stress = number(node, "initial_stress");
    if (const auto forks = node.get("forks"))
    {
        result.forks = read_forks(forks);
        const auto& f = *result.forks;
        if (node.get("target_fmol") || node.get("rate_fmol_per_min") || f.entry_phase == result.phase ||
            (result.analog.empty() && f.stall_per_analog) || (result.initial_progress && !f.initial_fired))
            throw std::invalid_argument("Fork-based replication derives its own target and speed and requires compatible phases and pools");
        if (f.polymerase && (result.analog.empty() || result.analog_weight != 1))
            throw std::invalid_argument("Polymerase competition requires an analog and excludes non-unit analog_weight");
        result.target = f.template_bp * f.nucleotides_per_bp / BioFVM::molecules_per_fmol;
    }
    if (!std::isnormal(BioFVM::real(result.target)) || (!result.forks && result.rate <= 0) || result.initial_progress > 1 ||
        result.recovery_threshold > result.arrest_threshold || result.nucleotide == result.analog ||
        (result.analog.empty() && result.analog_weight > 0))
        throw std::invalid_argument("Invalid replication capacity, competing species, or checkpoint thresholds");
    return result;
}
}
