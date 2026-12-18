#pragma once

#include "model.h"
#include "simulation/extensions/phenotype.h"

namespace BioFVM::extensions::glioblastoma
{
static KOKKOS_FUNCTION real ramp(real value, real lower, real upper)
{
    return fmin(real(1), fmax(real(0), (value - lower) / (upper - lower)));
}

struct OxygenResponse
{
    Tumor tumor;

    KOKKOS_FUNCTION real operator()(const PhenotypeCell& cell) const
    {
        if (cell.type() != tumor.type)
            return 1;
        cell.set_secretion(tumor.stimulant, tumor.secretion);
        if (cell.dead() || !cell.in_field())
            return 1;
        const auto oxygen = cell.concentration(tumor.oxygen);
        const auto hypoxia = ramp(tumor.necrosis_threshold - oxygen, 0,
                                  tumor.necrosis_threshold - tumor.necrosis_max);
        const auto necrosis = tumor.deterministic_necrosis && hypoxia > real(1e-16)
            ? largest_real : hypoxia * tumor.necrosis_rate;
        cell.set_death_rate(tumor.necrosis, necrosis);
        return ramp(oxygen, tumor.proliferation_threshold, tumor.proliferation_saturation) *
               cell.scalar(tumor.oncoprotein, tumor.oncoprotein_default);
    }
};
}
