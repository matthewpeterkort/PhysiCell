#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/field/host/well_fluid.h"
#include "simulation/population_records.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
// These values cross the device boundary verbatim. IDs retain their integer
// precision until matrix encoding, and volume derivatives stay on the host.
template<class T, std::size_t Scalars, bool HasId>
concept SnapshotTransport = DeviceRecord<T> &&
    sizeof(T) == Scalars * sizeof(real) + (HasId ? sizeof(gpu_cell_id) : 0) &&
    alignof(T) == (HasId ? alignof(gpu_cell_id) : alignof(real));

struct resident_snapshot_row
{
    gpu_cell_id id;
    real position[3], type, orientation[3], pressure;
    real death_rates[resident_death_models], radius, motility[3];
};

struct resident_snapshot_volume
{
    real total, nuclear, fluid;
};

static_assert(SnapshotTransport<resident_snapshot_row, 14, true>);
static_assert(SnapshotTransport<resident_snapshot_volume, 3, false>);
static_assert(std::same_as<decltype(resident_snapshot_row::id), gpu_cell_id>);
static_assert(std::same_as<decltype(resident_snapshot_row::position), real[3]>);
static_assert(std::same_as<decltype(resident_snapshot_row::orientation), real[3]>);
static_assert(std::same_as<decltype(resident_snapshot_row::motility), real[3]>);
static_assert(std::same_as<decltype(resident_snapshot_row::death_rates), real[resident_death_models]>);

struct snapshot_records
{
    position_frame frame{};
    std::vector<resident_cell> cells;
    std::vector<gpu_cell_location> locations;
};

struct snapshot_imported
{
    resident_imports rows;
    std::vector<resident_cell> seed_types;

    gpu_cell_id id(std::size_t slot) const
    {
        if (slot >= rows.size()) throw std::out_of_range("Invalid imported slot");
        return slot;
    }
    const resident_cell& cell(std::size_t slot) const { return seed_types.at(rows.types.at(slot)); }
};

struct snapshot_projection
{
    std::vector<resident_snapshot_row> rows;
    std::vector<resident_snapshot_volume> volumes;
    std::vector<gpu_cell_id> streamed_ids;
    bool dense_volume = false;
    // Physical slot -> representative in snapshot_records::cells.
    std::vector<std::uint32_t> profile_indices;

    // Retain populated buffers until the new layout is known. Clearing and
    // resizing here would zero-fill every row just before readback.
    void reset_selection()
    {
        streamed_ids.clear();
        profile_indices.clear();
        dense_volume = false;
    }
    void prepare(std::size_t count, bool stream)
    {
        if (stream || profile_indices.empty())
        {
            std::vector<resident_snapshot_row>{}.swap(rows);
            std::vector<resident_snapshot_volume>{}.swap(volumes);
            if (stream) streamed_ids.resize(count);
            return;
        }
        resize_capture(rows, count);
        if (dense_volume)
            resize_capture(volumes, count);
        else
            std::vector<resident_snapshot_volume>{}.swap(volumes);
    }

    std::size_t size() const { return streamed_ids.empty() ? rows.size() : streamed_ids.size(); }
    gpu_cell_id id(std::size_t slot) const { return streamed_ids.empty() ? rows.at(slot).id : streamed_ids.at(slot); }

    void validate(std::size_t representatives) const
    {
        if (profile_indices.size() != size() || !representatives ||
            (!streamed_ids.empty() && !rows.empty()) || volumes.size() != (dense_volume ? rows.size() : 0))
            throw std::logic_error("Incomplete compact cell profiles");
        for (auto record : profile_indices)
            if (record >= representatives) throw std::logic_error("Invalid snapshot representative");
    }

  private:
    // A new capture overwrites every element. Release oversized or outgrown
    // storage before allocating its replacement, without copying a stale frame.
    template<class Row>
    static void resize_capture(std::vector<Row>& buffer, std::size_t count)
    {
        if (count > buffer.capacity() || count < buffer.capacity() / 2)
        {
            std::vector<Row>{}.swap(buffer);
            buffer.reserve(count + count / 4);
        }
        buffer.resize(count);
    }
};

struct gpu_field;
struct snapshot_field
{
    std::size_t medium_changes_applied{};
    fluid_snapshot fluid;
    std::vector<double> gas_net_fmol;
    extracellular_snapshot extracellular;

    void capture(gpu_field& field);
};
}
