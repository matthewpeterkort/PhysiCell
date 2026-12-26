#pragma once

#include "simulation/cell/expression/chromatin.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/chromatin_program.h"
#include "simulation/intracellular/device/profile.h"

namespace BioFVM
{
// Columns are interned by locus name across types. Occupancies and the
// high-water mark of first-pass coverage are dimensionless and persistent.
struct resident_chromatin
{
    static constexpr bool changes_type = true;
    static constexpr bool retains_genome = true;
    using snapshot_type = std::vector<chromatin_state>;
    using parameters_type = chromatin_parameters;
  private:
    const chromatin_parameters* loci{};
    chromatin_state* states{};
    unsigned int width{};

  public:
    resident_chromatin() = default;

    // Initial output borrows host parameters and seeds directly into the snapshot.
    resident_chromatin(const chromatin_program& program, std::vector<chromatin_state>& captured, std::size_t slots)
        : loci(program.loci.data()), width(program.width())
    {
        captured.resize(slots * width);
        states = captured.data();
    }

    PC_HOST_DEVICE bool enabled() const { return width != 0; }
    PC_HOST_DEVICE const chromatin_parameters* parameters() const { return loci; }

    template<class Columns>
    void allocate(Columns& columns, cell_slot slots, const chromatin_parameters* parameters, unsigned int count)
    {
        loci = parameters;
        width = count;
        states = width ? columns.template allocate<chromatin_state>(slots, false, width) : nullptr;
    }

    PC_HOST_DEVICE chromatin_state* row(std::size_t slot) const
    {
        return width ? states + slot * width : nullptr;
    }

    PC_HOST_DEVICE void seed(std::size_t slot, const chemical_profile& profile) const
    {
        for (unsigned int col = 0; col < width; ++col) row(slot)[col] = {};
        for (auto i = profile.locus_first; i < profile.locus_end; ++i)
        {
            const auto& p = loci[i];
            row(slot)[p.column] = {p.reversible, p.persistent};
        }
    }

    // Retain shared names, clear retired loci and initialize newly expressed loci.
    PC_HOST_DEVICE void change_type(cell_slot slot, const chemical_profile* profiles,
                                    unsigned int from, unsigned int to) const
    {
        if (!width || from == to) return;
        const auto& old = profiles[from];
        const auto& next = profiles[to];
        for (unsigned int col = 0; col < width; ++col)
        {
            auto i = next.locus_first;
            while (i < next.locus_end && loci[i].column != col) ++i;
            if (i == next.locus_end)
            {
                row(slot)[col] = {};
                continue;
            }
            auto j = old.locus_first;
            while (j < old.locus_end && loci[j].column != col) ++j;
            if (j == old.locus_end)
                row(slot)[col] = {loci[i].reversible, loci[i].persistent};
        }
    }

    PC_HOST_DEVICE void retain_genome(cell_slot slot) const
    {
        for (unsigned int col = 0; col < width; ++col) row(slot)[col].covered = 0;
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        retain_genome(from);
        relocate(from, to);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < width; ++col) row(to)[col] = row(from)[col];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (width) stream.column(states, static_cast<std::size_t>(count) * width);
    }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (!width) return;
        archive.template expect<std::uint32_t>(0x43485201, "chromatin format");
        archive.template expect<std::uint32_t>(width, "chromatin columns");
    }

    template<class Values, class Download>
    void capture(Values& values, cell_slot count, Download download) const
    {
        values.resize(static_cast<std::size_t>(count) * width);
        if (!values.empty()) download(values.data(), states, values.size() * sizeof(chromatin_state));
    }
};
}
