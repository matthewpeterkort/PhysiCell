#include "simulation/population/output/restart/checkpoint.h"
#include "simulation/population/state.h"
#include "simulation/population/output/capture/atp_projection.h"
#include "gpu/context.h"
#include "io/checkpoint/columns.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace BioFVM
{
namespace
{
using PhysiCell::checkpoint::Archive;

// Uninitialized device padding can make equal histories bytewise unequal.
// Only clear tail bytes after the last declared member, before hashing.
// The layout, restore validation and all biological fields are unchanged.
template<class T>
void canonicalize(std::span<std::byte> bytes, std::size_t offset)
{
    if constexpr (std::is_same_v<T, plate_attachment> || std::is_same_v<T, intrinsic_apoptosis> || std::is_same_v<T, replication_state> ||
                  std::is_same_v<T, production_variation_state>)
    {
        // Hash block boundaries are part of the file format. A record may
        // straddle two blocks, so clear only the intersection with this one.
        for (auto i = offset - offset % sizeof(T); i < offset + bytes.size(); i += sizeof(T))
        {
            const auto tail = [&](std::size_t first, std::size_t end) {
                const auto begin = std::max(i + first, offset);
                const auto limit = std::min(i + end, offset + bytes.size());
                if (begin < limit)
                    std::fill_n(bytes.data() + (begin - offset), limit - begin, std::byte{});
            };
            if constexpr (std::is_same_v<T, plate_attachment>)
                tail(offsetof(T, attached) + sizeof(T::attached), sizeof(T));
            else if constexpr (std::is_same_v<T, intrinsic_apoptosis>)
                tail(offsetof(T, consumed) + sizeof(T::consumed), sizeof(T));
            else if constexpr (std::is_same_v<T, replication_state>)
                tail(offsetof(T, arrested) + sizeof(T::arrested), sizeof(T));
            else
            {
                using Activity = production_activity_state;
                using Capacity = expression_capacity_state;
                tail(offsetof(T, activity) + offsetof(Activity, initialized) + sizeof(Activity::initialized),
                     offsetof(T, capacity));
                tail(offsetof(T, capacity) + offsetof(Capacity, multiplier) + sizeof(Capacity::multiplier),
                     offsetof(T, requested_fmol));
                tail(offsetof(T, initialized) + sizeof(T::initialized), sizeof(T));
            }
        }
    }
}

struct DeviceTransfer
{
    static constexpr auto download = download_bytes;
    static constexpr auto upload = upload_bytes;
    template<class T> static void normalize(std::span<std::byte> bytes, std::size_t offset)
    {
        canonicalize<T>(bytes, offset);
    }
};

class Checkpoint_Columns : public PhysiCell::checkpoint::ColumnStream<DeviceTransfer>
{
  public:
    using ColumnStream::ColumnStream;

    void removals(double* totals, unsigned int width)
    {
        resident_removal_ledger::transfer(archive, *this, totals, width, upload_bytes);
    }

    void replication_error(replication_roundoff* state, cell_slot rows)
    {
        resident_replication::replication_error(archive, *this, state, rows, fill_bytes);
    }

    void chemistry(const resident_chemistry& state, cell_slot rows)
    {
        if (state.persistent.replication_forks.enabled() || state.persistent.apoptosis.enabled() || state.persistent.membrane_contacts.enabled())
            archive.expect<std::uint32_t>(0x43484d31, "molecular lifetime format");
        state.persistent.protein_synthesis.check_format(archive);
        state.persistent.mitosis.check_format(archive);
        state.persistent.fork_labels.check_format(archive);
        state.persistent.fork_response.check_format(archive);
        state.persistent.fork_handoff.check_format(archive);
        state.persistent.dormant_origins.check_format(archive);
        state.persistent.fork_recovery.check_format(archive);
        state.persistent.lesions.check_format(archive);
        state.persistent.chromatin.check_format(archive);
        state.persistent.production_variation.check_format(archive);
        state.checkpoint(*this, rows);
    }

    void atp(atp_projection view, cell_slot rows)
    {
        if (static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() / resident_atp_columns / sizeof(real))
            throw std::length_error("Checkpoint ATP column size overflows size_t");
        const auto row_count = static_cast<std::size_t>(rows);
        constexpr auto row_bytes = static_cast<std::size_t>(resident_atp_columns) * sizeof(real);
        const auto bytes = row_count * row_bytes;
        archive.expect<std::uint64_t>(bytes, "column size");
        device_buffer<real> staging;
        staging.reserve(static_cast<std::size_t>(atp_projection_rows) * resident_atp_columns);
        auto* gpu_bytes = reinterpret_cast<std::byte*>(staging.data());
        if (!archive.loading())
        {
            for (std::size_t offset = 0; offset < bytes;)
            {
                const auto size = std::min(bytes - offset, staging_bytes.size());
                const auto batch_start = offset;
                const auto batch_end = offset + size;
                const auto first_row = batch_start / row_bytes;
                const auto end_row = 1 + (batch_end - 1) / row_bytes;
                for (std::size_t row = first_row; row < end_row; row += atp_projection_rows)
                {
                    const auto chunk = static_cast<unsigned int>(
                        std::min<std::size_t>(atp_projection_rows, end_row - row));
                    materialize_atp_rows(view, row, chunk, staging.data());
                    const auto rows_start = row * row_bytes;
                    const auto rows_end = (row + chunk) * row_bytes;
                    const auto copy_start = std::max(batch_start, rows_start);
                    const auto copy_end = std::min(batch_end, rows_end);
                    if (copy_start < copy_end)
                        download_span<std::byte>(std::span{staging_bytes}.subspan(copy_start - batch_start, copy_end - copy_start),
                            {gpu_bytes + (copy_start - rows_start), copy_end - copy_start});
                }
                archive.transfer(std::span<std::byte>(staging_bytes.data(), size));
                offset += size;
            }
            return;
        }
        std::vector<std::byte> row_batch(static_cast<std::size_t>(atp_projection_rows) * row_bytes);
        std::size_t buffered = 0, restored = 0;
        const auto flush = [&] {
            const auto batch_rows = static_cast<unsigned int>(buffered / row_bytes);
            upload_bytes(staging.data(), row_batch.data(), buffered);
            restore_atp_validity(view, restored, batch_rows, staging.data());
            ExecutionSpace{}.fence("restore ATP validity");
            restored += batch_rows;
            buffered = 0;
        };
        for (std::size_t offset = 0; offset < bytes;)
        {
            const auto size = std::min(bytes - offset, staging_bytes.size());
            archive.transfer(std::span<std::byte>(staging_bytes.data(), size));
            std::size_t position = 0;
            while (position < size)
            {
                const auto take = std::min(size - position, row_batch.size() - buffered);
                std::memcpy(row_batch.data() + buffered, staging_bytes.data() + position, take);
                buffered += take;
                position += take;
                if (buffered == row_batch.size())
                    flush();
            }
            offset += size;
        }
        if (buffered % row_bytes || restored + buffered / row_bytes != row_count)
            throw std::runtime_error("Invalid checkpoint ATP column length");
        if (buffered)
            flush();
    }
};

void checkpoint_columns(Archive& archive, Checkpoint_Columns& stream, gpu_resident_cells& p, cell_slot count)
{
    auto& v = p.view;
    p.execution.checkpoint(stream);
    v.cells.checkpoint(stream, count);
    v.kinematics.checkpoint_locations(stream, count);
    v.volume.checkpoint_components(stream, count);
    v.cycle.checkpoint(stream, count);
    v.kinematics.checkpoint_motion(stream, count);
    v.cell_damage.checkpoint(stream, count);
    v.volume.checkpoint_targets(stream, count);
    v.kinematics.checkpoint_speed(stream, count);
    v.volume.checkpoint_geometry(stream, count);
    v.secretion.checkpoint(stream, count, p.secretion, v.substrates.fields());
    v.rates.checkpoint(stream, count);
    v.rule_state.checkpoint(stream, count);
    v.custom_data.checkpoint(stream, count);
    v.attacks.checkpoint(stream, count);
    v.springs.checkpoint(stream, archive, count, download_bytes, upload_bytes);

    // Linked traversal determines event priority. Rebuilding these lists from
    // the current positions could choose a different target after restart.
    p.spatial.checkpoint(stream, count);
    v.substrates.checkpoint(stream, count);
    v.adhesion.checkpoint(stream, count);
    v.attachment_limits.checkpoint(stream, count);
    v.internalized.checkpoint(stream, count);
    v.intracellular.checkpoint(stream, count);
    stream.chemistry(v.chemistry, count);
    v.plate.checkpoint(stream, count);
    v.extrusion.checkpoint(stream, count);
    v.footprints.checkpoint(stream, count);
    v.hypoxia.checkpoint(stream, count);
    v.temporal_adaptation.checkpoint(stream, count);
    v.temporal_twiddle.checkpoint(stream, count);
    v.temporal_memory.checkpoint(stream, count);
    v.temporal_persistence.checkpoint(stream, count);
    v.lineage.checkpoint(stream, count);
    v.metabolism.checkpoint(stream, count);
    v.atp_rates.checkpoint(stream, count, atp_projection{v.atp_rates, v.metabolism, v.cells.data()});
    v.buffer.checkpoint(stream, count);
    v.biosynthesis.checkpoint(stream, count);
}

} // namespace

static void rebuild_attack_index(std::size_t work_items, resident_attack_graph graph, cell_slot count,
                                            resident_control* control, bool distributed)
{
    Kokkos::parallel_for("rebuild_attack_index", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<std::size_t>(flat);
        if (rank >= count)
            return;
        const auto slot = static_cast<cell_slot>(rank);
        if (!graph.reconstruct(slot, count, [=](cell_slot* head, cell_slot source) {
                return exchange_slot(head, source, distributed);
            }))
            set_bits(&control->exhausted, 1u, distributed);
    });
}

void checkpoint_resident_cells(gpu_resident_cells& p, PhysiCell::checkpoint::Archive& archive)
{
    gpu_finish_pending_work();
    archive.expect(p.view.runtime.capacity, "slot capacity");
    archive.expect(p.view.volume.split(), "host volume placement");
    archive.expect(p.view.springs.width(), "spring budget");
    archive.expect(p.view.custom_data.width(), "custom values");
    archive.expect(p.spatial.mechanics_voxels, "mechanics mesh");
    archive.expect<std::uint32_t>(p.history.enabled(), "snapshot setting");
    archive.expect<std::uint32_t>(p.compact_snapshots, "snapshot format");
    archive.expect<std::uint32_t>(p.view.spatial.members != nullptr, "traversal mode");
    archive.expect<std::uint64_t>(p.volume.profiles.capacity(), "volume profiles");
    archive.expect<std::uint64_t>(p.cycle.phenotype_profiles.capacity(), "phenotype profiles");
    p.clocks.checkpoint(archive);
    p.history.checkpoint_rows(archive);
    resident_control control{};
    if (!archive.loading())
    {
        resident_cell_count(p);
        control = p.execution.control.read();
    }
    archive.value(control.count);
    archive.value(control.next_id);
    archive.value(control.population_events);
    archive.value(control.interaction_removals);
    const auto count = control.count;
    if (count > p.view.runtime.capacity || control.next_id < count || p.history.rows() > p.view.runtime.capacity ||
        control.interaction_removals > p.view.runtime.capacity)
        throw std::runtime_error("Invalid checkpoint population counters");
    if (archive.loading())
    {
        if (p.execution.columns.paged())
            p.execution.columns.resize(std::max(count, p.history.rows()), 0);
        p.execution.schedule(p.execution.refresh_work_rows ? count : p.view.runtime.capacity, p.view.runtime.capacity);
    }
    Checkpoint_Columns stream(archive);
    checkpoint_columns(archive, stream, p, count);
    p.history.checkpoint(archive, stream, p.clocks.mechanics_epoch, p.execution.columns.row_limit(),
                         {p.spatial.pairs.data(), p.spatial.radii, p.keys.sorted_positions}, p.keys.mechanics_index, download_bytes, upload_bytes);
    const auto fluid = p.execution.field.liquid.capture();
    if (fluid.volume_ml)
    {
        archive.expect<std::uint32_t>(0x4c495101, "well fluid format");
        auto cursor = static_cast<std::uint64_t>(fluid.cursor);
        double amount = fluid.volume_ml;
        archive.value(cursor);
        archive.value(amount);
        if (archive.loading()) p.execution.field.liquid.restore(cursor, amount);
        p.execution.field.column.checkpoint(stream, archive);
        p.execution.field.chemistry.checkpoint(stream, archive);
        if (p.execution.field.column.layered() && p.view.plate.enabled())
        {
            auto sample = static_cast<std::uint8_t>(p.sample_clearance);
            archive.value(sample);
            if (sample > 1) throw std::runtime_error("Invalid checkpoint clearance sampling flag");
            p.sample_clearance = sample;
        }
    }
    if (archive.loading())
    {
        p.execution.control.publish(control);
        if (p.view.attacks && count)
        {
            p.view.attacks.clear_index(count, fill_bytes);
            rebuild_attack_index(static_cast<std::size_t>(resident_blocks(count)) * resident_block,
                p.view.attacks, count, p.view.runtime.control, p.view.runtime.distributed);
        }
        p.keys.reset();
        p.projection.invalidate();
    }
}
} // namespace BioFVM
