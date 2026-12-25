#include "simulation/field/device/storage.h"
#include "simulation/field/host/liquid_delivery.h"
#include "gpu/execution.h"

#include <algorithm>

namespace BioFVM
{
namespace
{
struct liquid_totals
{
    double before{}, removed{}, surplus{}, after{};
};
}

// Stage every sample against the same pre-event state. Only the small,
// deterministic reductions cross the device boundary when receipts are on.
void deliver_locally(gpu_field& field, const liquid_event& event, const fluid_transfer& transfer,
                     std::vector<Medium_Receipt>* receipts)
{
    const auto& program = field.liquid.definition();
    const auto count = field.p.nv;
    const auto fields = field.p.ns;
    const auto lanes = std::min(4096u, count);
    const auto work = static_cast<std::size_t>(fields) * lanes;
    const liquid_delivery plan(program, count, event, transfer);
    const double displacement = plan.displaced_ml;
    device_buffer<delivery_voxel> coefficients;
    const auto* map = coefficients.upload(plan.voxels);
    device_buffer<real> stock;
    const auto* incoming = stock.upload(event.incoming);
    device_buffer<liquid_totals> scratch;
    scratch.reserve(work + fields);
    auto* partial = scratch.data();
    auto* totals = partial + work;
    auto* values = field.concentrations.data();
    const auto rounding = field.chemistry.roundoff();
    const ExecutionSpace space{};
    Kokkos::parallel_for("well_sample", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto s = row / lanes;
        const auto c = rounding.field(values, s);
        liquid_totals sum{};
        for (auto i = row % lanes; i < count; i += lanes)
        {
            const auto v = map[i];
            const double opening = c.load(i);
            sum.before += v.fraction * opening;
            sum.removed += v.removed_ml * opening;
            sum.surplus += v.surplus_ml * (v.retain * opening + v.add * incoming[s]);
        }
        partial[row] = sum;
    });
    Kokkos::parallel_for("well_displaced_mixture", RowRange(space, 0, fields), KOKKOS_LAMBDA(std::size_t s) {
        liquid_totals sum{};
        for (auto i = s * lanes; i < (s + 1) * lanes; ++i)
        {
            sum.before += partial[i].before;
            sum.removed += partial[i].removed;
            sum.surplus += partial[i].surplus;
        }
        if (displacement > 0) sum.surplus /= displacement;
        totals[s] = sum;
    });
    Kokkos::parallel_for("well_refill", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto s = row / lanes;
        const auto c = rounding.field(values, s);
        double amount{};
        for (auto i = row % lanes; i < count; i += lanes)
        {
            const auto v = map[i];
            c.store(i, v.retain * c.load(i) + v.add * incoming[s] + v.deficit * totals[s].surplus);
            amount += v.fraction * c.load(i);
        }
        partial[row].after = amount;
    });
    if (!receipts)
    {
        space.fence();
        return;
    }
    Kokkos::parallel_for("well_post_transfer", RowRange(space, 0, fields), KOKKOS_LAMBDA(std::size_t s) {
        double amount{};
        for (auto i = s * lanes; i < (s + 1) * lanes; ++i) amount += partial[i].after;
        totals[s].after = amount;
    });
    std::vector<liquid_totals> result(fields);
    download_bytes(result.data(), totals, sizeof(liquid_totals) * fields);
    const auto sequence = medium_schedule_cursor(field);
    for (unsigned int s = 0; s < fields; ++s)
    {
        const Medium_Change change{event.step, s, event.return_sample ? Medium_Action::return_sample : Medium_Action::transfer,
                                   real(event.withdraw_ml / transfer.before_ml), event.incoming[s]};
        const auto& sum = result[s];
        receipts->push_back({sequence + s + 1, change, count, sum.before * count, sum.after * count,
                             transfer, sum.removed * 1e9 / program.field_units_per_mM[s]});
    }
}
}
