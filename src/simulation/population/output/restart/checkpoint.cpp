#include "simulation/population/output/restart/checkpoint.h"
#include "simulation/mechanics/population/springs/links.h"
#include "simulation/population/output/capture/atp_projection.h"
#include "gpu/context.h"
#include "io/checkpoint/archive.h"

#include <algorithm>
#include <bit>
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

    void plate(plate_attachment* state, cell_slot rows)
    {
        if (!state) return;
        archive.expect<std::uint32_t>(0x504c5401, "plate attachment format");
        column(state, rows);
    }

    void extrusion(live_extrusion* state, cell_slot rows)
    {
        if (!state) return;
        archive.expect<std::uint32_t>(0x45585401, "live extrusion format");
        column(state, rows);
    }

    void spreading(cell_footprint* state, cell_slot rows)
    {
        if (!state) return;
        archive.expect<std::uint32_t>(0x41524501, "cell footprint format");
        column(state, rows);
    }

    void chemistry(const resident_chemistry& state, cell_slot rows)
    {
        if (state.forks || state.apoptosis || state.membrane_contacts)
            archive.expect<std::uint32_t>(0x43484d31, "molecular lifetime format");
        if (state.growth || state.maintenance)
        {
            archive.expect<std::uint32_t>(0x50524f31, "protein synthesis format");
            archive.expect<std::uint32_t>((state.growth ? 1u : 0u) | (state.maintenance ? 2u : 0u),
                                          "protein synthesis columns");
        }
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
        if (state.locus_width)
        {
            archive.expect<std::uint32_t>(0x43485201, "chromatin format");
            archive.expect<std::uint32_t>(state.locus_width, "chromatin columns");
        }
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

    template<class T, class Valid> void spring_column(const resident_view& view, std::size_t rows,
                                                     T* column, T unused, Valid valid)
    {
        if (!column)
            return;
        const auto degree = view.spring_degree;
        const auto per_batch = std::max<std::size_t>(1, batch_bytes / sizeof(T) / degree);
        std::vector<unsigned int> counts(std::min(per_batch, rows));
        std::vector<T> values(std::min(per_batch, rows) * degree);
        for (std::size_t start = 0; start < rows; start += per_batch)
        {
            const auto active = std::min(per_batch, rows - start);
            download_bytes(counts.data(), view.spring_counts + start, active * sizeof(unsigned int));
            const auto bytes = active * degree * sizeof(T);
            auto* chunk = column + start * degree;
            if (!archive.loading())
                download_bytes(values.data(), chunk, bytes);
            std::size_t used = 0;
            for (std::size_t i = 0; i < active; ++i)
            {
                if (counts[i] > degree)
                    throw std::runtime_error("Invalid checkpoint spring degree");
                if (!archive.loading() && counts[i])
                    std::memmove(values.data() + used, values.data() + i * degree, counts[i] * sizeof(T));
                used += counts[i];
            }
            // Expand live edge data backwards on load so it can share the staging buffer.
            auto edges = std::span(values).first(used);
            archive.transfer(std::as_writable_bytes(edges));
            if (!std::all_of(edges.begin(), edges.end(), valid))
                throw std::runtime_error("Invalid checkpoint spring data");
            if (archive.loading())
            {
                for (std::size_t i = active; i-- > 0;)
                {
                    used -= counts[i];
                    auto* row = values.data() + i * degree;
                    std::memmove(row, values.data() + used, counts[i] * sizeof(T));
                    std::fill(row + counts[i], row + degree, unused);
                }
                upload_bytes(chunk, values.data(), bytes);
            }
        }
    }

    void springs(const resident_view& view, std::size_t rows)
    {
        spring_column(view, rows, view.spring_targets, gpu_no_contact, [=](cell_slot slot) { return slot < rows; });
        if (view.spring_owners)
        {
            archive.expect<std::uint32_t>(0x53505231, "spring ownership format");
            constexpr auto owners = static_cast<unsigned char>(spring_owner::all);
            spring_column(view, rows, view.spring_owners, static_cast<unsigned char>(0),
                [](unsigned char mask) { return mask != 0 && !(mask & ~owners); });
        }
    }
};

template <class T> T read_scalar(const T* device)
{
    T result{};
    download_bytes(&result, device, sizeof(T));
    return result;
}

void checkpoint_columns(Checkpoint_Columns& stream, gpu_resident_cells& p, cell_slot count)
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
    stream.column(v.damage, count);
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
    stream.column(v.custom_values, static_cast<std::size_t>(count) * v.custom_width);
    stream.column(v.attacks.records, count);
    stream.column(v.spring_counts, count);
    stream.springs(v, count);

    // Linked traversal determines event priority. Rebuilding these lists from
    // the current positions could choose a different target after restart.
    stream.column(v.heads, p.mechanics_voxels);
    stream.column(v.tails, p.mechanics_voxels);
    stream.column(v.members, count);
    stream.column(p.voxel_reach.data(), p.mechanics_voxels);
    if (v.substrate_profiles)
        stream.column(v.substrate_profiles, count);
    if (v.affinity_profiles)
        stream.column(v.affinity_profiles, count);
    if (v.attachment_limits)
        stream.column(v.attachment_limits, count);
    if (v.internalized_substrates)
        stream.column(v.internalized_substrates, static_cast<std::size_t>(count) * v.substrates_count);
    v.intracellular.checkpoint(stream, count);
    stream.chemistry(v.chemistry, count);
    stream.plate(v.plate, count);
    stream.extrusion(v.extrusion, count);
    stream.spreading(v.footprints, count);
    v.hypoxia.checkpoint(stream, count);
    v.lineage.checkpoint(stream, count);
    if (v.metabolism.width)
        stream.column(v.metabolism.values, static_cast<std::size_t>(count) * v.metabolism.width);
    if (v.atp_rates.enabled())
        stream.atp(v, count);
    v.buffer.checkpoint(stream, count);
    v.biosynthesis.checkpoint(stream, count);
}

// A snapshot may precede the next mechanics pass. Keep the geometry from
// the previous pass, including any cells removed since it ran. Rebuild
// transient secretion ranges and sort workspace from the current locations.
void checkpoint_contacts(Archive& archive, Checkpoint_Columns& stream, gpu_resident_cells& p)
{
    if (!p.capture_contacts || !p.mechanics_epoch)
        return;
    cell_slot count = archive.loading() ? 0 : read_scalar(p.contact_population.data());
    archive.value(count);
    if (count > p.contact_rows || p.contact_rows > p.columns.row_limit())
        throw std::runtime_error("Invalid checkpoint contact population");
    if (archive.loading())
        upload_bytes(p.contact_population.data(), &count, sizeof(count));

    stream.column(p.contact_counts, count);
    stream.column(p.contact_ids, count);
    if (p.contact_reach)
        stream.column(p.contact_reach, count);
    if (p.contact_axial)
    {
        archive.expect<std::uint32_t>(0x41584901, "axial contact format");
        stream.column(p.contact_axial, count);
    }
    stream.column(p.contact_locations.data(), count);
    stream.column(p.contact_heads.data(), p.mechanics_voxels);
    stream.column(p.contact_members.data(), count);
    stream.column(p.pairs.data(), count);
    stream.column(p.radii, count);
    stream.column(p.sorted_positions, count);
    stream.column(p.maximum_extent.data(), 1);
    stream.column(p.compact_maximum_extent.data(), 1);
    if (p.view.members)
        return;

    auto& index = p.mechanics_index;
    auto* slots = index.slots[0];
    auto* ranges = index.offsets.data() ? index.offsets.data() : index.slots[1];
    stream.range(index.sorted_slots, slots, count);
    std::size_t bins = p.mechanics_voxels;
    if (index.layout == bin_layout::occupied)
    {
        const auto words = index.masks.capacity();
        stream.column(index.masks.data(), words);
        stream.column(index.prefixes.data(), words);
        bins = static_cast<std::size_t>(read_scalar(index.prefixes.data() + words - 1)) +
               std::popcount(read_scalar(index.masks.data() + words - 1));
        if (bins > count || bins > p.mechanics_voxels)
            throw std::runtime_error("Invalid occupied bin count in checkpoint");
    }
    stream.range(index.ranges, ranges, bins + 1);
    if (archive.loading())
    {
        index.sorted_slots = slots;
        index.ranges = ranges;
    }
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
        const auto target = graph[slot].target;
        if (target == gpu_no_contact)
            return;
        if (target >= count || target == slot)
        {
            resident_set_bits(&control->exhausted, 1u, distributed);
            return;
        }
        auto* head = &graph.links[target].first_attacker;
        const auto previous = exchange_slot(head, slot, distributed);
        graph.link_before(slot, previous);
    });
}

void checkpoint_resident_cells(gpu_resident_cells& p, PhysiCell::checkpoint::Archive& archive)
{
    gpu_finish_pending_work();
    archive.expect(p.view.capacity, "slot capacity");
    archive.expect(p.view.volumes.first_host, "host volume placement");
    archive.expect(p.view.spring_degree, "spring budget");
    archive.expect(p.view.custom_width, "custom values");
    archive.expect(p.mechanics_voxels, "mechanics mesh");
    archive.expect<std::uint32_t>(p.capture_contacts, "snapshot setting");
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
    archive.value(p.contact_rows);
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
    if (count > p.view.capacity || control.next_id < count || p.contact_rows > p.view.capacity ||
        control.interaction_removals > p.view.capacity)
        throw std::runtime_error("Invalid checkpoint population counters");
    if (archive.loading())
    {
        if (p.columns.paged())
            p.columns.resize(std::max(count, p.contact_rows), 0);
        schedule_population(p, p.refresh_work_rows ? count : p.view.capacity, p.view.capacity);
    }
    Checkpoint_Columns stream(archive);
    checkpoint_columns(stream, p, count);
    checkpoint_contacts(archive, stream, p);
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
        if (p.field.column.layered() && p.view.plate)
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
            fill_bytes(p.view.attacks.links, 0xff, static_cast<std::size_t>(count) * sizeof(attack_links));
            rebuild_attack_index(static_cast<std::size_t>(resident_blocks(count)) * resident_block,
                p.view.attacks, count, p.control.data(), p.view.distributed);
        }
        p.diffusion_index_dirty = true;
        p.projected_count = 0;
    }
}
} // namespace BioFVM
