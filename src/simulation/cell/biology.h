#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"

#include <cstdint>

namespace BioFVM
{
enum class supply_source : unsigned char { none, concentration, uptake };

struct response_curve
{
    real half{}, power{1};

    PC_HOST_DEVICE inline real activation(real value) const;
};

struct growth_control
{
    response_curve nutrient, crowding, biomass;
    supply_source source{};
    unsigned int input{};
    real entry_rate{};
};

struct hypoxia_response
{
    real threshold{}, induction_time{}, recovery_time{}, initial{};
    unsigned int substrate{};

    PC_HOST_DEVICE inline real advance(real memory, real oxygen, real dt) const;
};

struct fiber_direction
{
    real axis[3]{};
    real alignment{};
};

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
}
