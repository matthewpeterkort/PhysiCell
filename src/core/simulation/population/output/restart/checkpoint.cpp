#include "simulation/population/output/restart/checkpoint.h"
#include "simulation/population/state.h"
#include "simulation/population/output/capture/atp_projection.h"
#include "gpu/context.h"
#include "io/checkpoint/archive.h"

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

// A single bounded staging buffer serves both mapped and device columns.
// All kernels have joined the primary stream before the first transfer.
class Checkpoint_Columns
{
    Archive& archive;
    static constexpr std::size_t batch_bytes = 4u * 1024 * 1024;
    std::vector<std::byte> buffer{batch_bytes};

  public:
    explicit Checkpoint_Columns(Archive& file) : archive(file) {}


    template <class T> void range(const T* source, T* destination, std::size_t count)
    {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("Checkpoint column size overflows size_t");
        if (count && !(archive.loading() ? destination : source))
            throw std::logic_error("Missing active checkpoint column");
        const auto bytes = count * sizeof(T);
        archive.expect<std::uint64_t>(bytes, "column size");
        for (std::size_t offset = 0; offset < bytes;)
        {
            const auto size = std::min(bytes - offset, buffer.size());
            auto batch = std::span(buffer).first(size);
            if (!archive.loading())
            {
                download_bytes(batch.data(), reinterpret_cast<const std::byte*>(source) + offset, size);
                canonicalize<T>(batch, offset);
            }
            archive.transfer(batch);
            if (archive.loading())
                upload_bytes(reinterpret_cast<std::byte*>(destination) + offset, batch.data(), size);
            offset += size;
        }
    }

    template <class T> void column(T* pointer, std::size_t rows)
    {
        range(pointer, pointer, pointer ? rows : 0);
    }

    void removals(double* totals, unsigned int width)
    {
        if constexpr (sizeof(real) == sizeof(float))
        {
            // Old FP32 checkpoints start with an aligned column length. The
            // odd tag distinguishes new double totals without changing FP64.
            constexpr std::uint32_t tag = 0x524d5601;
            if (archive.loading() && !archive.next_is(tag))
            {
                archive.expect<std::uint64_t>(sizeof(float) * width, "legacy removal totals");
                std::vector<float> previous(width);
                archive.transfer(std::as_writable_bytes(std::span(previous)));
                const std::vector<double> converted(previous.begin(), previous.end());
                upload_bytes(totals, converted.data(), width * sizeof(double));
                return;
            }
            archive.expect(tag, "removal totals format");
        }
        column(totals, width);
    }

    void replication_error(replication_roundoff* state, cell_slot rows)
    {
        // The older stream starts here with an aligned column byte count.
        // An odd tag cannot be mistaken for its low word.
        constexpr std::uint32_t tag = 0x524e4401;
        if (archive.loading() && !archive.next_is(tag))
        {
            if (rows) fill_bytes(state, 0, sizeof(*state) * rows);
            return;
        }
        archive.expect(tag, "replication roundoff format");
        column(state, rows);
    }

    template<class T>
    void tagged_column(std::uint32_t tag, const char* description, T* state, cell_slot rows)
    {
        archive.expect(tag, description);
        column(state, rows);
    }

    void chemistry(const resident_chemistry& state, cell_slot rows)
    {
        if (state.forks || state.apoptosis || state.membrane_contacts)
            archive.expect<std::uint32_t>(0x43484d31, "molecular lifetime format");
        state.persistent.protein_synthesis.check_format(archive);
        if (state.mitosis) archive.expect<std::uint32_t>(0x4d495401, "mitotic progression format");
        if (state.labels) archive.expect<std::uint32_t>(0x4c424c31, "labels format");
        if (state.response) archive.expect<std::uint32_t>(0x46525303, "response format");
        if (state.handoff) archive.expect<std::uint32_t>(0x484f4601, "fork handoff format");
        if (state.dormant_origins)
            archive.expect<std::uint32_t>(0x444f5231, "dormant origin format");
        if (state.fork_recovery)
            archive.expect<std::uint32_t>(0x46524b32, "fork recovery format");
        if (state.lesion_width)
        {
            archive.expect<std::uint32_t>(0x4c455302, "lesion class format");
            archive.expect<std::uint32_t>(state.lesion_width, "lesion columns");
        }
        state.persistent.chromatin.check_format(archive);
        if (state.variation_width)
        {
            archive.expect<std::uint32_t>(0x50565231, "production variation format");
            archive.expect<std::uint32_t>(state.variation_width, "production variation columns");
        }
        state.checkpoint(*this, rows);
    }

    void atp(resident_view view, cell_slot rows)
    {
        if (rows > std::numeric_limits<std::size_t>::max() / resident_atp_columns / sizeof(real))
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
                const auto size = std::min(bytes - offset, buffer.size());
                const auto batch_start = offset;
                const auto batch_end = offset + size;
                const auto first_row = batch_start / row_bytes;
                const auto end_row = (batch_end + row_bytes - 1) / row_bytes;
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
                        download_bytes(buffer.data() + (copy_start - batch_start),
                                       gpu_bytes + (copy_start - rows_start), copy_end - copy_start);
                }
                archive.transfer(std::span<std::byte>(buffer.data(), size));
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
            const auto size = std::min(bytes - offset, buffer.size());
            archive.transfer(std::span<std::byte>(buffer.data(), size));
            std::size_t position = 0;
            while (position < size)
            {
                const auto take = std::min(size - position, row_batch.size() - buffered);
                std::memcpy(row_batch.data() + buffered, buffer.data() + position, take);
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

template <class T> T read_scalar(const T* device)
{
    T result{};
    download_bytes(&result, device, sizeof(T));
    return result;
}

void checkpoint_columns(Archive& archive, Checkpoint_Columns& stream, gpu_resident_cells& p, cell_slot count)
{
    auto& v = p.view;
    stream.column(p.field.concentrations.data(), p.field.concentrations.capacity());
    stream.column(v.cells, count);
    stream.column(v.locations, count);
    const auto prefix = std::min(v.volumes.first_host, count);
    stream.column(v.volumes.device, prefix);
    stream.column(v.volumes.tail, count - prefix);
    stream.column(v.slot_profiles, count);
    stream.column(v.pressure, count);
    stream.column(v.orientation, count);
    stream.column(v.motility_values, count);
    stream.column(v.bias_direction, count);
    v.cell_damage.checkpoint(stream, count);
    stream.column(v.calcified, count);
    stream.column(v.rupture_volume, count);
    stream.column(v.nuclear_target, count);
    stream.column(v.cytoplasmic_target, count);
    stream.column(v.migration_speed, count);
    stream.column(v.geometry_type, count);
    stream.column(v.nuclei, count);
    // Earlier archives reserve eight secretion positions before the two death columns.
    constexpr unsigned int legacy_width = 8;
    for (unsigned int s = 0; s < std::max(legacy_width, v.substrates_count); ++s)
        stream.column(s < p.secretion_columns.size() ? p.secretion_columns[s].values : nullptr, count);
    for (auto* rates : v.rates.death)
        stream.column(rates, count);
    v.rule_state.checkpoint(stream, count);
    v.custom_data.checkpoint(stream, count);
    v.attacks.checkpoint(stream, count);
    v.springs.checkpoint(stream, archive, count, download_bytes, upload_bytes);

    // Linked traversal determines event priority. Rebuilding these lists from
    // the current positions could choose a different target after restart.
    stream.column(v.heads, p.mechanics_voxels);
    stream.column(v.tails, p.mechanics_voxels);
    stream.column(v.members, count);
    stream.column(p.voxel_reach.data(), p.mechanics_voxels);
    if (v.substrate_profiles)
        stream.column(v.substrate_profiles, count);
    v.adhesion.checkpoint(stream, count);
    v.attachment_limits.checkpoint(stream, count);
    if (v.internalized_substrates)
        stream.column(v.internalized_substrates, static_cast<std::size_t>(count) * v.substrates_count);
    v.intracellular.checkpoint(stream, count);
    stream.chemistry(v.chemistry, count);
    v.plate.checkpoint(stream, count);
    v.extrusion.checkpoint(stream, count);
    v.footprints.checkpoint(stream, count);
    v.hypoxia.checkpoint(stream, count);
    v.lineage.checkpoint(stream, count);
    if (v.metabolism.width)
        stream.column(v.metabolism.values, static_cast<std::size_t>(count) * v.metabolism.width);
    if (v.atp_rates.enabled())
        stream.atp(v, count);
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
            resident_set_bits(&control->exhausted, 1u, distributed);
    });
}

void checkpoint_resident_cells(gpu_resident_cells& p, PhysiCell::checkpoint::Archive& archive)
{
    gpu_finish_pending_work();
    archive.expect(p.view.capacity, "slot capacity");
    archive.expect(p.view.volumes.first_host, "host volume placement");
    archive.expect(p.view.springs.width(), "spring budget");
    archive.expect(p.view.custom_data.width(), "custom values");
    archive.expect(p.mechanics_voxels, "mechanics mesh");
    archive.expect<std::uint32_t>(p.history.enabled(), "snapshot setting");
    archive.expect<std::uint32_t>(p.compact_snapshots, "snapshot format");
    archive.expect<std::uint32_t>(p.view.members != nullptr, "traversal mode");
    archive.expect<std::uint64_t>(p.volume_profiles.capacity(), "volume profiles");
    archive.expect<std::uint64_t>(p.phenotype_profiles.capacity(), "phenotype profiles");
    archive.value(p.diffusion_epoch);
    archive.value(p.phenotype_epoch);
    archive.value(p.mechanics_epoch);
    // Keep the checkpoint's equal-step weights as the encoding for the last interval.
    auto weights = adams_bashforth_weights(p.previous_mechanics_dt, p.previous_mechanics_dt);
    archive.value(weights.current);
    archive.value(weights.previous);
    if (archive.loading())
        p.previous_mechanics_dt = -real(2) * weights.previous;
    p.history.checkpoint_rows(archive);
    resident_control control{};
    if (!archive.loading())
    {
        resident_cell_count(p);
        control = read_scalar(p.control.data());
    }
    archive.value(control.count);
    archive.value(control.next_id);
    archive.value(control.population_events);
    archive.value(control.interaction_removals);
    const auto count = control.count;
    if (count > p.view.capacity || control.next_id < count || p.history.rows() > p.view.capacity ||
        control.interaction_removals > p.view.capacity)
        throw std::runtime_error("Invalid checkpoint population counters");
    if (archive.loading())
    {
        if (p.columns.paged())
            p.columns.resize(std::max(count, p.history.rows()), 0);
        schedule_population(p, p.refresh_work_rows ? count : p.view.capacity, p.view.capacity);
    }
    Checkpoint_Columns stream(archive);
    checkpoint_columns(archive, stream, p, count);
    p.history.checkpoint(archive, stream, p.mechanics_epoch, p.columns.row_limit(),
                         {p.pairs.data(), p.radii, p.sorted_positions}, p.mechanics_index, download_bytes, upload_bytes);
    const auto fluid = p.field.liquid.capture();
    if (fluid.volume_ml)
    {
        archive.expect<std::uint32_t>(0x4c495101, "well fluid format");
        auto cursor = static_cast<std::uint64_t>(fluid.cursor);
        double amount = fluid.volume_ml;
        archive.value(cursor);
        archive.value(amount);
        if (archive.loading()) p.field.liquid.restore(cursor, amount);
        p.field.column.checkpoint(stream, archive);
        p.field.chemistry.checkpoint(stream, archive);
        if (p.field.column.layered() && p.view.plate.enabled())
        {
            auto sample = static_cast<std::uint8_t>(p.sample_clearance);
            archive.value(sample);
            if (sample > 1) throw std::runtime_error("Invalid checkpoint clearance sampling flag");
            p.sample_clearance = sample;
        }
    }
    if (archive.loading())
    {
        upload_bytes(p.control.data(), &control, sizeof(control));
        if (p.view.attacks && count)
        {
            p.view.attacks.clear_index(count, fill_bytes);
            rebuild_attack_index(static_cast<std::size_t>(resident_blocks(count)) * resident_block,
                p.view.attacks, count, p.control.data(), p.view.distributed);
        }
        p.diffusion_index_dirty = true;
        p.projected_count = 0;
    }
}
} // namespace BioFVM
