#pragma once

#include "simulation/population.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
class Cell_Definitions;
class Config_Node;
class Resident_Population;
class Run_Output;
struct PhysiCell_Settings;
namespace checkpoint { class Archive; class Inputs; }

class Insertion_Schedule
{
    struct Batch
    {
        double step;
        std::vector<BioFVM::scheduled_cell> cells;
        std::vector<BioFVM::initial_measurement> measurements;
    };
    std::vector<Batch> batches;
    std::uint64_t next = 0;
    std::size_t count = 0;

public:
    static Insertion_Schedule load(Config_Node schedule, const BioFVM::Microenvironment& field,
                                   const Cell_Definitions& definitions, const PhysiCell_Settings& settings,
                                   checkpoint::Inputs* inputs);
    std::size_t cell_count() const { return count; }
    bool due_at(double time, double dt) const;
    void apply_due(Resident_Population& cells, double time, double dt, Run_Output& output);
    void transfer_cursor(checkpoint::Archive& archive, double time, double dt);
};
}
