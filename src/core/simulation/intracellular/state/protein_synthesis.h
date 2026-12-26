#pragma once

#include "simulation/cell/metabolism/budget.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/protein_synthesis_program.h"

namespace BioFVM
{
class resident_protein_synthesis
{
    friend struct protein_synthesis_binding;
    protein_growth_state* growth{};
    maintenance_history* maintenance{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    using snapshot_type = resident_protein_synthesis_snapshot;

    PC_HOST_DEVICE bool enabled() const { return growth || maintenance; }
    PC_HOST_DEVICE bool tracks_growth() const { return growth != nullptr; }
    PC_HOST_DEVICE bool has_pending(cell_slot slot) const { return growth && growth[slot].pending != 0; }
    PC_HOST_DEVICE real shortfall(cell_slot slot) const { return maintenance ? maintenance[slot].fraction : 0; }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        if (growth) growth[slot] = {};
        if (maintenance) maintenance[slot] = {};
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        if (growth) growth[to] = growth[from].split();
        if (maintenance) maintenance[to] = maintenance[from];
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (growth) growth[to] = growth[from];
        if (maintenance) maintenance[to] = maintenance[from];
    }

    PC_HOST_DEVICE bool advance(cell_slot slot, const protein_synthesis_program& program,
                                real residues, const atp_budget& energy, real dt) const
    {
        if (program.solid_yield > 0)
        {
            growth[slot].incorporate(program.solid_yield, residues);
            if (!std::isfinite(growth[slot].pending)) return false;
        }
        if (program.memory_min > 0)
            maintenance[slot].advance(energy, dt, program.memory_min);
        return true;
    }

    PC_HOST_DEVICE bool apply(cell_slot slot, real& nuclear, real& cytoplasm, real fraction) const
    {
        return !growth || growth[slot].apply(nuclear, cytoplasm, fraction);
    }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (!enabled()) return;
        archive.template expect<std::uint32_t>(0x50524f31, "protein synthesis format");
        archive.template expect<std::uint32_t>((growth ? 1u : 0u) | (maintenance ? 2u : 0u),
                                               "protein synthesis columns");
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (growth) stream.column(growth, count);
        if (maintenance) stream.column(maintenance, count);
    }

    template<class Download> void capture(snapshot_type& values, cell_slot count, Download download) const
    {
        static_assert(sizeof(protein_growth_state) == sizeof(real) && sizeof(maintenance_history) == sizeof(real));
        values.resize({growth != nullptr, maintenance != nullptr}, count);
        if (count && growth) download(values.pending_solid.data(), growth, count * sizeof(real));
        if (count && maintenance) download(values.maintenance_history.data(), maintenance, count * sizeof(real));
    }
};
}
