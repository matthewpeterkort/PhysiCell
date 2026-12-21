#include "cell_measurements.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/intracellular_chemistry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace PhysiCell
{
using namespace BioFVM;

bool initial_targets_doubled(Cycle& cycle, int phase)
{
    const auto& phases = cycle.model().phases;
    for (int index = phase; index > 0; --index)
    {
        if (phases[index].entry == Phase_Entry_Action::double_volume_targets)
            return true;
        if (phases[index - 1].division_at_phase_exit)
            return false;
    }
    return false;
}

void append_measurement(std::vector<initial_measurement>& values, Cell_Definition& definition,
                        std::size_t row, std::string_view label, double value)
{
    const auto& c = definition.phenotype.intracellular_chemistry;
    if (row >= gpu_no_contact || !std::isfinite(value) || value < 0 || value > largest_real ||
        (value && !std::isnormal(real(value))))
        throw std::invalid_argument("Invalid measured cell value for " + std::string(label));
    initial_measurement item{static_cast<cell_slot>(row), measured_quantity::pool, 0, real(value)};
    if (label == "phase_index")
    {
        auto& cycle = definition.phenotype.cycle;
        if (value != std::floor(value) || value >= cycle.model().phases.size())
            throw std::invalid_argument("Invalid measured phase_index");
        item.quantity = measured_quantity::phase;
        item.index = static_cast<unsigned int>(value);
        const bool was_doubled = initial_targets_doubled(cycle, cycle.data.current_phase_index);
        const bool doubled = initial_targets_doubled(cycle, item.index);
        item.value = doubled == was_doubled ? real(1) : doubled ? real(2) : real(0.5);
    }
    else if (label == "phase_elapsed")
        item.quantity = measured_quantity::elapsed;
    else if (!c)
        throw std::invalid_argument("Missing intracellular chemistry for " + std::string(label));
    else if (label.starts_with("pool_fmol."))
    {
        const auto name = label.substr(std::string_view("pool_fmol.").size());
        const auto found = std::find_if(c->species.begin(), c->species.end(),
                                        [&](const auto& s) { return s.name == name; });
        if (found == c->species.end())
            throw std::invalid_argument("Unknown measured chemical pool " + std::string(name));
        item.index = static_cast<unsigned int>(found - c->species.begin());
    }
    else if (label == "dna_lesions" && c->dna_damage)
        item.quantity = measured_quantity::lesions;
    else if (label == "replication_fraction" && c->replication && value <= 1)
        item.quantity = measured_quantity::progress;
    else if (label == "dna_nucleotide_fmol" && c->replication)
        item.quantity = measured_quantity::nucleotide;
    else if (label == "dna_analog_fmol" && c->replication && !c->replication->analog.empty())
        item.quantity = measured_quantity::analog;
    else
        throw std::invalid_argument("Invalid or unsupported cell measurement " + std::string(label));
    for (auto it = values.rbegin(); it != values.rend() && it->row == row; ++it)
        if (it->quantity == item.quantity && (item.quantity != measured_quantity::pool || it->index == item.index))
            throw std::invalid_argument("Repeated cell measurement " + std::string(label));
    values.push_back(item);
}

void validate_measurements(std::span<const initial_measurement> row, Cell_Definition& definition,
                           unsigned int phase)
{
    const auto& c = definition.phenotype.intracellular_chemistry;
    if (!c || !c->replication)
        return;
    const auto& replication = *c->replication;
    double fraction = 0, bound = 0;
    for (const auto& item : row)
    {
        if (item.quantity == measured_quantity::phase)
            phase = item.index;
        if (item.quantity == measured_quantity::progress)
            fraction = item.value;
        if (item.quantity == measured_quantity::nucleotide ||
            (item.quantity == measured_quantity::analog && replication.forks))
            bound += item.value;
    }
    if (fraction > 0 && phase != replication.phase)
        throw std::invalid_argument("Positive replication_fraction requires the replication phase");
    if (fraction > 0 && replication.forks && !replication.forks->initial_fired)
        throw std::invalid_argument("Measured progress requires initially fired origins");
    if (fraction * replication.target > bound * (1 + 4 * std::numeric_limits<real>::epsilon()))
        throw std::invalid_argument("Measured DNA-bound inventory cannot account for replication_fraction");
}
}
