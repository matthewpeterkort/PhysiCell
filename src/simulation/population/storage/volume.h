#pragma once

#include "simulation/cell/types.h"
#include "gpu/device_buffer.h"
#include "simulation/precision.h"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct volume_components
{
    real nuclear, fluid, nuclear_solid, cytoplasmic_solid;
};

static_assert(sizeof(volume_components) == 4 * sizeof(real));

// In a staged launch, first_host is the initial slot in the current batch.
struct volume_column
{
    volume_components* device{};
    volume_components* tail{};
    cell_slot first_host{};

    KOKKOS_FUNCTION volume_components& operator[](cell_slot slot) const
    {
        return slot < first_host ? device[slot] : tail[slot - first_host];
    }
};

struct volume_pipeline
{
    static constexpr unsigned int batch_size = 262'144;
    ExecutionSpace owner;
    phase_event ready;
    std::array<phase_event, 3> completed;
    std::array<ExecutionSpace, 3> spaces;
    std::array<device_buffer<volume_components>, 3> buffers;

    explicit volume_pipeline(ExecutionSpace space) : owner(space),
        spaces(Kokkos::Experimental::partition_space(space, 1, 1, 1))
    {
        for (auto& buffer : buffers)
            buffer.reserve(batch_size, 0, owner);
    }
};

class host_volumes
{
    Kokkos::View<volume_components*, Kokkos::SharedHostPinnedSpace> storage;
    std::vector<std::unique_ptr<volume_pipeline>> pipelines;

public:
    ~host_volumes()
    {
        if (storage.data())
            ExecutionSpace{}.fence("release volume tail");
    }

    volume_components* allocate(cell_slot slots)
    {
        if (static_cast<std::size_t>(slots) > std::numeric_limits<std::size_t>::max() / sizeof(volume_components))
            throw std::length_error("Host volume storage exceeds size_t");
        storage = decltype(storage)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "volume tail"), slots);
        return storage.data();
    }

    volume_pipeline& local_pipeline(const ExecutionSpace& owner)
    {
        for (auto& pipeline : pipelines)
            if (pipeline->owner == owner)
                return *pipeline;
        return *pipelines.emplace_back(std::make_unique<volume_pipeline>(owner));
    }
};
} // namespace BioFVM
