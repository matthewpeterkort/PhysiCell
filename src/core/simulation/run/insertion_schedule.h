#pragma once

#include "simulation/population/api.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "io/input/model_fields.h"

namespace physicell_api { struct InsertionT; }

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
class Cell_Definitions;
class Resident_Population;
class Run_Output;
struct PhysiCell_Settings;
namespace checkpoint { class Archive; class Inputs; }

struct Insertion_Requirements
{
    std::size_t count{};
    bool measured_volume{};
};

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
    Insertion_Requirements needs;

public:
#ifdef PHYSICELL_CAPTURE_PREPARED
    const auto& prepared_batches() const { return batches; }
#endif
    static Insertion_Schedule load(const Model_List<physicell_api::InsertionT>& schedule, const BioFVM::Microenvironment& field,
                                   const Cell_Definitions& definitions, const PhysiCell_Settings& settings,
                                   checkpoint::Inputs* inputs);
    Insertion_Requirements requirements() const { return needs; }
    bool due_at(double time, double dt) const;
    void apply_due(Resident_Population& cells, double time, double dt, Run_Output& output);
    void transfer_cursor(checkpoint::Archive& archive, double time, double dt);
};
}
