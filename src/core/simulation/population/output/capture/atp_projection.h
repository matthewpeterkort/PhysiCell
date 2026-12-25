#pragma once

#include "simulation/population/phenotype/metabolism/atp.h"
#include "simulation/population/state.h"
#include "gpu/execution.h"

#include <cstddef>

namespace BioFVM
{
inline constexpr cell_slot atp_projection_rows = 8192;

inline void materialize_atp_rows(resident_view view, std::size_t offset, unsigned int rows, real* output)
{
    if (!rows)
        return;
    Kokkos::parallel_for("materialize_atp", RowRange(ExecutionSpace{}, 0, rows), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = static_cast<cell_slot>(offset + row);
        view.atp_rates.materialize(slot, view.cells[slot].type, view.metabolism.row(slot),
                                   output + row * resident_atp_columns);
    });
}

inline void restore_atp_validity(resident_view view, std::size_t offset, unsigned int rows, const real* values)
{
    if (!rows)
        return;
    Kokkos::parallel_for("restore_atp_validity", RowRange(ExecutionSpace{}, 0, rows), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = static_cast<cell_slot>(offset + row);
        const auto* source = values + row * resident_atp_columns;
        std::uint8_t any = 0;
        for (unsigned int column = 0; column < resident_atp_columns; ++column)
            any |= source[column] != real(0) ? std::uint8_t{1} : std::uint8_t{0};
        view.atp_rates.valid[slot] = any;
    });
}
}
