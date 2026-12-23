#pragma once

#include "simulation/cell/types.h"

namespace BioFVM
{
PC_HOST_DEVICE
inline void filter_interaction_claims(gpu_interaction_result& result, gpu_cell_id id,
                                       const unsigned long long* claimed)
{
    if (result.ingest != gpu_no_contact && claimed[result.ingest] != id)
        result.ingest = gpu_no_contact;
    // If one actor claims a target twice, ingestion takes precedence.
    if (result.fuse != gpu_no_contact && (result.fuse == result.ingest || claimed[result.fuse] != id))
        result.fuse = gpu_no_contact;
}
}
