#pragma once

#include "simulation/population/phenotype/metabolism/atp.h"
#include "simulation/population/state.h"
#include "simulation/population/output/transfer.h"
#include "gpu/execution.h"

#include <cstddef>

namespace BioFVM
{
inline constexpr cell_slot atp_projection_rows = 8192;

struct atp_projection
{
    resident_atp_fluxes accounting;
    resident_metabolic_fluxes fluxes;
    const resident_cell_state* cells;
};

inline void materialize_atp_rows(atp_projection view, std::size_t offset, unsigned int rows, real* output)
{
    if (!rows)
        return;
    Kokkos::parallel_for("materialize_atp", RowRange(ExecutionSpace{}, 0, rows), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = static_cast<cell_slot>(offset + row);
        view.accounting.materialize(slot, view.cells[slot].type, view.fluxes.row(slot),
                                   output + row * resident_atp_columns);
    });
}

inline void restore_atp_validity(atp_projection view, std::size_t offset, unsigned int rows, const real* values)
{
    if (!rows)
        return;
    Kokkos::parallel_for("restore_atp_validity", RowRange(ExecutionSpace{}, 0, rows), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = static_cast<cell_slot>(offset + row);
        const auto* source = values + row * resident_atp_columns;
        view.accounting.restore(slot, source);
    });
}

struct capture_atp
{
    resident_metabolic_fluxes fluxes;
    const resident_cell_state* cells;

    void operator()(resident_atp_fluxes accounting, std::span<real> output) const
    {
        const atp_projection projection{accounting, fluxes, cells};
        device_buffer<real> staging;
        const auto count = output.size() / resident_atp_columns;
        staging.reserve(std::min<std::size_t>(atp_projection_rows, count) * resident_atp_columns);
        for (std::size_t offset = 0; offset < count; offset += atp_projection_rows)
        {
            const auto rows = std::min<std::size_t>(atp_projection_rows, count - offset);
            materialize_atp_rows(projection, offset, rows, staging.data());
            const auto size = rows * resident_atp_columns;
            download_span<real>(output.subspan(offset * resident_atp_columns, size), {staging.data(), size});
        }
    }
};
}
