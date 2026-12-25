#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/population/storage/column_storage.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace BioFVM
{
resident_lineage lineage_storage::allocate(column_storage& columns, cell_slot slots, bool extrusion)
{
    // Live phase changes and death onset can share a step with division and losses.
    const auto events_per_slot = 5u + unsigned(extrusion);
    if (static_cast<std::size_t>(slots) > std::numeric_limits<std::size_t>::max() /
                                          (events_per_slot * sizeof(lineage_event)))
        throw std::length_error("Lineage event buffer size overflows");
    auto* ancestry = columns.allocate<lineage_entry>(slots);
    events.reserve(static_cast<std::size_t>(slots) * events_per_slot);
    count.reserve(1);
    fill_bytes(count.data(), 0, sizeof(unsigned long long));
    return {ancestry, events.data(), count.data(), events.capacity()};
}

std::vector<lineage_event> lineage_storage::drain()
{
    unsigned long long size = 0;
    download_bytes(&size, count.data(), sizeof(size));
    if (size > events.capacity())
        throw std::runtime_error("Lineage event capacity exceeded");
    if (!size)
        return {};

    std::vector<lineage_event> result(size);
    download_bytes(result.data(), events.data(), result.size() * sizeof(lineage_event));
    fill_bytes(count.data(), 0, sizeof(size));
    std::sort(result.begin(), result.end(),
              [](const auto& a, const auto& b)
              {
                  if (a.kind != b.kind)
                      return a.kind < b.kind;
                  return a.kind == lineage_event_kind::division ? a.daughter < b.daughter : a.cell < b.cell;
              });
    return result;
}
} // namespace BioFVM
