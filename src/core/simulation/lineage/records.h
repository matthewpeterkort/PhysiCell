#pragma once

#include <cstdint>
#include <vector>

namespace BioFVM
{
enum class lineage_event_kind : unsigned char { division, loss, death_onset, phase_change, origin_firing, synthesis_onset, apoptosis_commitment,
                                                 mitotic_slippage, cytokinesis_failure, missegregation, live_extrusion };
struct lineage_event
{
    std::uint64_t cell, daughter;
    lineage_event_kind kind;
    double physical_time{};
};

struct lineage_entry
{
    std::uint64_t founder, parent, generation;
};
struct resident_lineage_snapshot
{
    bool enabled{};
    std::vector<lineage_entry> ancestry;
};
}
