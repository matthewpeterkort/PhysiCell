#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/parameters.h"
#include "simulation/population/api.h"
#include "simulation/metabolic_columns.h"

#include <cstddef>

namespace BioFVM
{
class resident_biosynthesis_view
{
    const resident_biosynthesis_type* types = nullptr;
    const resident_biosynthesis_term* terms = nullptr;
    real* values = nullptr;

  public:
    using snapshot_type = biosynthesis_snapshot;
    resident_biosynthesis_view() = default;
    resident_biosynthesis_view(const resident_biosynthesis_type* config, const resident_biosynthesis_term* inputs,
                               real* data) : types(config), terms(inputs), values(data) {}

    template<class Download> void capture(snapshot_type& output, std::size_t rows, Download download) const
    {
        output.capture(values, rows * resident_biosynthesis_columns, download);
    }

    PC_HOST_DEVICE bool enabled() const
    {
        return types != nullptr && terms != nullptr && values != nullptr;
    }

    PC_HOST_DEVICE real read_biomass(cell_slot slot) const
    {
        return values ? values[static_cast<std::size_t>(slot) * resident_biosynthesis_columns] : real(0);
    }

    PC_HOST_DEVICE real volume_rate(cell_slot slot, unsigned int type) const
    {
        if (!values || !types)
            return real(0);
        const auto coefficient = types[type].volume_per_biomass;
        return coefficient > real(0) ? read_biomass(slot) * coefficient : real(0);
    }

    PC_HOST_DEVICE void clear(cell_slot slot) const
    {
        if (!values)
            return;
        for (unsigned int column = 0; column < resident_biosynthesis_columns; ++column)
            values[static_cast<std::size_t>(slot) * resident_biosynthesis_columns + column] = 0;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        clear(slot);
    }

    PC_HOST_DEVICE void change_type(cell_slot slot) const
    {
        clear(slot);
    }

    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const
    {
        (void)parent;
        clear(daughter);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (!values)
            return;
        for (unsigned int column = 0; column < resident_biosynthesis_columns; ++column)
            values[static_cast<std::size_t>(to) * resident_biosynthesis_columns + column] =
                values[static_cast<std::size_t>(from) * resident_biosynthesis_columns + column];
    }

    PC_HOST_DEVICE inline void update(cell_slot slot, const resident_cell_attributes& cell,
                                metabolic_flux_row fluxes) const;

    template<class Stream>
    void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (values)
            stream.column(values, static_cast<std::size_t>(rows) * resident_biosynthesis_columns);
    }
};

} // namespace BioFVM
