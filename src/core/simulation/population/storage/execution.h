#pragma once

#include "simulation/field/device/storage.h"
#include "simulation/population/storage/column_storage.h"
#include "simulation/population/storage/control.h"
#include "simulation/population/storage/schedule.h"
#include "simulation/contracts/binding.h"
#include "simulation/motion_grid.h"

namespace BioFVM
{
struct resident_runtime
{
    resident_control* control{};
    cell_slot capacity{};
    unsigned seed{};
    bool distributed{};
};
static_assert(DeviceRecord<resident_runtime>);

template<class T> T read_scalar(const T* device)
{
    static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
    T result{};
    download_bytes(&result, device, sizeof(T));
    return result;
}

class population_control_storage
{
    device_buffer<resident_control> counters;

  public:
    resident_runtime bind(cell_slot count, cell_slot capacity, unsigned seed, bool distributed)
    {
        counters.upload(std::array{resident_control{.count = count, .next_id = count}});
        return {counters.data(), capacity, seed, distributed};
    }

    resident_control read() const { return read_scalar(counters.data()); }
    void publish(const resident_control& state) { upload_bytes(counters.data(), &state, sizeof(state)); }
};

struct population_clocks
{
    std::uint64_t diffusion_epoch{}, phenotype_epoch{}, mechanics_epoch{};
    real previous_mechanics_dt{};

    void checkpoint(auto& archive)
    {
        archive.value(diffusion_epoch);
        archive.value(phenotype_epoch);
        archive.value(mechanics_epoch);
        auto weights = adams_bashforth_weights(previous_mechanics_dt, previous_mechanics_dt);
        archive.value(weights.current);
        archive.value(weights.previous);
        if (archive.loading()) previous_mechanics_dt = -real(2) * weights.previous;
    }
};

struct population_execution
{
    gpu_field& field;
    column_storage columns;
    population_control_storage control;
    gpu_motion_step motion{};
    gpu_gradient_spacing spacing{};
    real voxel_volume{};
    cell_slot work_rows{};
    device_scope cell_scope = device_scope::all;
    bool refresh_work_rows{};

    explicit population_execution(gpu_field& source) : field(source), columns(source.devices) {}

    void checkpoint(auto& stream)
    {
        stream.column(field.concentrations.data(), field.concentrations.capacity());
    }

    void schedule(cell_slot count, cell_slot capacity)
    {
        const auto next = population_schedule::resolve(count, capacity, columns.row_limit(), field.devices.size());
        work_rows = next.rows;
        cell_scope = next.primary ? device_scope::primary : device_scope::all;
    }
};
}
