#pragma once

#include "../../population/columns.cuh"

namespace BioFVM
{
static __device__ real glioblastoma_ramp(real value, real lower, real upper)
{
    return fmin(real(1), fmax(real(0), (value - lower) / (upper - lower)));
}

static __device__ real glioblastoma_scalar(resident_view view, cell_slot slot, unsigned int column, real fallback)
{
    return view.custom_width ? view.custom_values[static_cast<std::size_t>(slot) * view.custom_width + column] : fallback;
}

static __device__ real glioblastoma_oxygen_response(resident_view view, cell_slot slot, const real* density,
    unsigned int voxels, int voxel, const glioblastoma_tumor& tumor)
{
    const auto& cell = view.cells[slot];
    if (cell.type != tumor.type)
        return 1;
    resident_set_rate(view, slot, tumor.stimulant, tumor.secretion);
    if (cell.death >= 0 || voxel < 0)
        return 1;
    const auto oxygen = density[static_cast<std::size_t>(tumor.oxygen) * voxels + voxel];
    const auto hypoxia = glioblastoma_ramp(tumor.necrosis_threshold - oxygen, 0,
                                          tumor.necrosis_threshold - tumor.necrosis_max);
    const auto necrosis = tumor.deterministic_necrosis && hypoxia > real(1e-16)
        ? largest_real : hypoxia * tumor.necrosis_rate;
    resident_set_rate(view, slot, resident_max_substrates + tumor.necrosis, necrosis);
    return glioblastoma_ramp(oxygen, tumor.proliferation_threshold, tumor.proliferation_saturation) *
        glioblastoma_scalar(view, slot, tumor.oncoprotein, tumor.oncoprotein_default);
}
} // namespace BioFVM
