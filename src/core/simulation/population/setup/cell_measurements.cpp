#include "simulation/population/setup/cell_measurements.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/intracellular/records/profile.h"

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
    else if (label == "plate_area_um2")
    {
        const auto& p = definition.phenotype.plate.spreading;
        const auto total = definition.phenotype.volume.total;
        if (!p.target_area || value <= 0 || total / value > p.maximum_height || total / value < p.minimum_height)
            throw std::invalid_argument("plate_area_um2 requires spreading and an admissible height");
        item.quantity = measured_quantity::plate_area;
    }
    else if (label == "plate_traction_pN")
    {
        if (!definition.phenotype.plate.spreading.traction_min)
            throw std::invalid_argument("plate_traction_pN requires spreading.traction");
        item.quantity = measured_quantity::plate_traction;
    }
    else if (label == "plate_gap_um" || label == "plate_attached")
    {
        if (!definition.phenotype.plate.enabled || (label == "plate_attached" && value != 0 && value != 1))
            throw std::invalid_argument("Plate measurements require plate_attachment and a binary plate_attached value");
        item.quantity = label == "plate_gap_um" ? measured_quantity::plate_gap : measured_quantity::plate_attached;
    }
    else if (!c)
        throw std::invalid_argument("Missing intracellular chemistry for " + std::string(label));
    else if (label.starts_with("pool_fmol."))
    {
        const auto name = label.substr(std::string_view("pool_fmol.").size());
        if (const auto& synthesis = definition.phenotype.protein_synthesis)
            for (const auto& protein : synthesis->proteins)
                if (protein.initial_molecules && protein.name == name)
                    throw std::invalid_argument("Counted initial molecules cannot also be set by CSV");
        const auto found = std::find_if(c->species.begin(), c->species.end(),
                                        [&](const auto& s) { return s.name == name; });
        if (found == c->species.end())
            throw std::invalid_argument("Unknown measured chemical pool " + std::string(name));
        for (const auto& gene : c->gene_expression)
            if (gene.transcript == name)
            {
                const double molecules = value * molecules_per_fmol;
                if (molecules > maximum_counted_molecules || std::abs(molecules - std::nearbyint(molecules)) > 1e-8)
                    throw std::invalid_argument("Transcripts require whole, representable initial molecules");
            }
        const auto partition = std::find_if(c->division_partition.begin(), c->division_partition.end(),
            [&](const auto& rule) {
                return rule.mode == "binomial" && rule.pools.size() == 1 && rule.pools.front() == name;
            });
        if (c->apoptosis && c->apoptosis->pore_counting == Pore_Counting::stochastic && c->apoptosis->pore == name)
        {
            const double molecules = value * molecules_per_fmol;
            if (molecules > maximum_counted_molecules || std::abs(molecules - std::nearbyint(molecules)) > 1e-8)
                throw std::invalid_argument("Stochastic pores require whole, representable initial molecules");
        }
        if (partition != c->division_partition.end())
        {
            const double molecules = value * molecules_per_fmol;
            const double max_representable = 0.25 / std::numeric_limits<real>::epsilon();
            if (molecules > std::min(9007199254740991.0, max_representable) ||
                std::abs(molecules - std::nearbyint(molecules)) > 1e-8)
                throw std::invalid_argument("Measured binomial pool requires an integral, representable molecule count");
        }
        item.index = static_cast<unsigned int>(found - c->species.begin());
    }
    else if (label.starts_with("dna_lesions."))
    {
        const auto key = label.substr(std::string_view("dna_lesions.").size());
        const auto& classes = c->lesion_classes;
        const auto found = std::find_if(classes.begin(), classes.end(),
                                        [&](const auto& damage) { return damage.lesion_class == key; });
        if (found == classes.end()) throw std::invalid_argument("Unknown lesion measurement " + std::string(key));
        item.quantity = measured_quantity::named_lesions;
        item.index = static_cast<unsigned int>(found - classes.begin());
    }
    else if (label == "dna_lesions" && c->dna_damage)
        item.quantity = measured_quantity::lesions;
    else if (c->mitosis && (label == "chromosome_units" || label == "unattached_units" || label == "merotelic_units"))
    {
        if (value > (1U << 23) || std::floor(value) != value || (!value && label == "chromosome_units"))
            throw std::invalid_argument("Expected whole chromosome groups for " + std::string(label));
        item.quantity = label == "chromosome_units" ? measured_quantity::chromosomes :
            label == "unattached_units" ? measured_quantity::unattached : measured_quantity::merotelic;
    }
    else if (label == "replication_fraction" && c->replication && value <= 1)
        item.quantity = measured_quantity::progress;
    else if (label == "dna_nucleotide_fmol" && c->replication)
        item.quantity = measured_quantity::nucleotide;
    else if (label == "dna_analog_fmol" && c->replication && !c->replication->analog.empty())
        item.quantity = measured_quantity::analog;
    else
        throw std::invalid_argument("Invalid or unsupported cell measurement " + std::string(label));
    for (auto it = values.rbegin(); it != values.rend() && it->row == row; ++it)
        if (it->quantity == item.quantity && ((item.quantity != measured_quantity::pool && item.quantity != measured_quantity::named_lesions) || it->index == item.index))
            throw std::invalid_argument("Repeated cell measurement " + std::string(label));
    values.push_back(item);
}

void validate_measurements(std::span<const initial_measurement> row, Cell_Definition& definition,
                           unsigned int phase, double depth_um)
{
    const auto& c = definition.phenotype.intracellular_chemistry;
    const auto& plate = definition.phenotype.plate;
    if (plate.enabled)
    {
        auto gap = plate.initial_gap_um;
        auto attached = plate.initially_attached;
        for (const auto& item : row)
        {
            if (item.quantity == measured_quantity::plate_gap) gap = item.value;
            if (item.quantity == measured_quantity::plate_attached) attached = item.value != 0;
        }
        if (!attached)
            for (const auto& item : row)
            {
                if (item.quantity == measured_quantity::plate_area && plate.spreading.round_on_release)
                    throw std::invalid_argument("Cannot specify plate_area_um2 for a detached round cell");
                if (item.quantity == measured_quantity::plate_traction && item.value > 0)
                    throw std::invalid_argument("Nonzero plate_traction_pN requires an attached cell");
            }
        if (gap > depth_um) throw std::invalid_argument("Measured plate gap exceeds medium depth");
        if (attached && gap > 0)
            throw std::invalid_argument("An attached cell needs zero plate gap");
    }
    if (!c || !c->replication)
        return;
    const auto& replication = *c->replication;
    double fraction = 0, bound = 0;
    const auto reference = c->mitosis ? c->mitosis->reference_units : 1u;
    double units = reference, free = -1, wrong = -1;
    for (const auto& item : row)
    {
        if (item.quantity == measured_quantity::phase)
            phase = item.index;
        if (item.quantity == measured_quantity::progress)
            fraction = item.value;
        if (item.quantity == measured_quantity::chromosomes) units = item.value;
        if (item.quantity == measured_quantity::unattached) free = item.value;
        if (item.quantity == measured_quantity::merotelic) wrong = item.value;
        if (item.quantity == measured_quantity::nucleotide ||
            (item.quantity == measured_quantity::analog && replication.forks))
            bound += item.value;
    }
    if ((free >= 0 || wrong >= 0) && (!c->mitosis || phase != c->mitosis->phase ||
                                       free < 0 || wrong < 0 || free + wrong > units))
        throw std::invalid_argument("Measure both spindle counts in M and keep their sum within chromosome_units");
    if (fraction > 0 && phase != replication.phase)
        throw std::invalid_argument("Positive replication_fraction requires the replication phase");
    if (fraction > 0 && replication.forks && !replication.forks->initial_fired)
        throw std::invalid_argument("Measured progress requires initially fired origins");
    if (replication.forks && replication.forks->origin_licensing)
    {
        const auto& f = *replication.forks;
        const auto& loading = *f.origin_licensing;
        for (const auto& item : row)
            if (item.quantity == measured_quantity::pool && c->species[item.index].name == loading.loaded_helicase)
            {
                const real per_fmol = real(molecules_per_fmol / loading.helicases_per_origin);
                if (phase == replication.phase && item.value * per_fmol < real(f.initial_fired))
                    throw std::invalid_argument("Measured helicase cannot support the initially fired origins");
                if (loading.limit_loading && item.value > real(f.licensed_origins) / per_fmol)
                    throw std::invalid_argument("Measured helicase exceeds physical origin capacity");
            }
    }
    if (fraction * replication.target * (units / reference) > bound * (1 + 4 * std::numeric_limits<real>::epsilon()))
        throw std::invalid_argument("Measured DNA-bound inventory cannot account for replication_fraction");
}
}
