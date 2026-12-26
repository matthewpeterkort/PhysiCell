#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include "simulation/cell/types.h"
#include "simulation/primitives/inheritance/partition.h"
#include "simulation/cell/metabolism/parameters.h"

#include <cmath>
#include <cstddef>

namespace BioFVM
{
class intracellular_pool_row
{
    real* values;

  public:
    explicit PC_HOST_DEVICE intracellular_pool_row(real* amounts) : values(amounts) {}

    PC_HOST_DEVICE real* data() const
    {
        return values;
    }

    PC_HOST_DEVICE real operator[](unsigned int substrate) const
    {
        return values[substrate];
    }

    PC_HOST_DEVICE real& at(unsigned int substrate) const
    {
        return values[substrate];
    }
};

// Amounts are in fmol. Membrane parameters are indexed by cell type,
// whereas each live cell has its own row of amounts. Zero width disables both.
class resident_intracellular_pools
{
    real* amounts{};
    const resident_membrane* parameters{};
    unsigned int width{};
    const primitives::membrane_carrier* carriers{};

  public:
    using snapshot_type = membrane_snapshot;
    resident_intracellular_pools() = default;
    resident_intracellular_pools(real* data, const resident_membrane* layout, unsigned int columns,
                                 const primitives::membrane_carrier* table)
        : amounts(data), parameters(layout), width(columns), carriers(table) {}

    static constexpr bool changes_type = false;
    PC_HOST_DEVICE bool enabled() const { return width != 0; }
    PC_HOST_DEVICE unsigned int columns() const { return width; }
    PC_HOST_DEVICE const primitives::membrane_carrier* carrier_range(unsigned int first) const
    {
        return carriers + first;
    }
    PC_HOST_DEVICE real* seed_amounts(cell_slot slot) const { return width ? row(slot).data() : nullptr; }

    template<class Download>
    void capture(snapshot_type& output, std::size_t count, const std::vector<resident_membrane>& layout,
                 Download download) const
    {
        output.configure(layout);
        output.amounts.resize(count * width);
        if (!output.amounts.empty()) download(output.amounts.data(), amounts, output.amounts.size() * sizeof(real));
    }

    explicit operator bool() const
    {
        return width != 0;
    }

    PC_HOST_DEVICE intracellular_pool_row row(cell_slot slot) const
    {
        return intracellular_pool_row{amounts + static_cast<std::size_t>(slot) * width};
    }

    PC_HOST_DEVICE const resident_membrane& membrane(unsigned int type, unsigned int substrate) const
    {
        return parameters[static_cast<std::size_t>(type) * width + substrate];
    }

    PC_HOST_DEVICE real available(cell_slot slot, unsigned int substrate) const
    {
        return fmax(real(0), amount(slot, substrate));
    }

    PC_HOST_DEVICE real concentration(cell_slot slot, unsigned int substrate, real volume) const
    {
        return width && volume > 0 ? amount(slot, substrate) / (volume * real(1e-3)) : real(0);
    }

    PC_HOST_DEVICE void set_concentration(cell_slot slot, unsigned int substrate, real volume, real value) const
    {
        amount(slot, substrate) = value * volume * real(1e-3);
    }

    PC_HOST_DEVICE void commit_exchange(cell_slot slot, unsigned int substrate, real volume,
                                        real final_concentration, real retained_rate, real dt) const
    {
        auto& stored = amount(slot, substrate);
        // A zero flux must be an identity. Update gains directly in fmol.
        // For depletion the positive implicit root avoids subtractive cancellation.
        if (retained_rate > 0)
            stored += dt * retained_rate;
        else if (retained_rate < 0)
            stored = final_concentration * (volume * real(1e-3));
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, real volume) const
    {
        for (unsigned int s = 0; s < width; ++s)
            set_concentration(slot, s, volume, membrane(type, s).initial);
    }

    PC_HOST_DEVICE void divide(cell_slot parent, cell_slot daughter) const
    {
        for (unsigned int s = 0; s < width; ++s)
        {
            amount(daughter, s) = primitives::split_equally(amount(parent, s));
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int s = 0; s < width; ++s)
            amount(to, s) = amount(from, s);
    }

    PC_HOST_DEVICE void absorb(cell_slot source, cell_slot target, unsigned int source_type) const
    {
        for (unsigned int s = 0; s < width; ++s)
        {
            amount(source, s) += amount(target, s) * membrane(source_type, s).transfer;
            amount(target, s) = 0;
        }
    }

    PC_HOST_DEVICE real release(cell_slot slot, unsigned int type, unsigned int substrate) const
    {
        const auto fraction = membrane(type, substrate).release;
        auto& stored = amount(slot, substrate);
        if (!(fraction > 0 && stored > 0))
            return 0;
        const auto released = stored * fraction;
        stored = 0;
        return released;
    }

    template <class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (width)
            stream.column(amounts, static_cast<std::size_t>(rows) * width);
    }

  private:
    PC_HOST_DEVICE real& amount(cell_slot slot, unsigned int substrate) const
    {
        return amounts[static_cast<std::size_t>(slot) * width + substrate];
    }
};
} // namespace BioFVM
