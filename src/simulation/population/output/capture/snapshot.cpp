#include "simulation/population/output/capture/snapshot.h"
#include "simulation/population/snapshot.h"
#include "simulation/field/device.h"
#include "gpu/algorithms.h"
#include "simulation/population/output/capture/contact_graph_capture.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/mechanics/population/contacts/pair_geometry.h"
#include "simulation/population/storage/columns.h"
#include "simulation/population/phenotype/input.h"
#include "simulation/population/output/capture/atp_projection.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace BioFVM
{
static void resident_read_cells(std::size_t work_items, resident_view view, resident_cell* output,
                                           unsigned int offset, unsigned int count, const unsigned int* selected)
{
    Kokkos::parallel_for("resident_read_cells", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = flat;
        if (row >= count)
            return;
        const auto slot = selected ? selected[offset + row] : offset + row;
        auto& cell = output[row];
        const auto& state = view.cells[slot];
        static_cast<resident_cell_attributes&>(cell) = state;
        cell.substrate_profile = view.substrate_profiles ? view.substrate_profiles[slot] : 0;
        cell.affinity_profile = view.affinity_profiles ? view.affinity_profiles[slot] : 0;
        cell.attachment_limit = view.attachment_limit(slot);
        cell.radius = state.radius;
        cell.elapsed = state.elapsed;
        cell.rupture_volume = view.rupture_volume ? view.rupture_volume[slot] : real(0);
        cell.phenotype = resident_phenotype_input(view, slot);
        cell.pressure = view.pressure ? view.pressure[slot] : real(0);
        cell.geometry_type = view.geometry_type ? view.geometry_type[slot] : state.type;
        cell.nuclei = view.nuclei ? view.nuclei[slot] : 1;
        cell.speed = view.migration_speed ? view.migration_speed[slot] : view.types[state.type].motility.speed;
        cell.cytoplasmic_target = view.cytoplasmic_target ? view.cytoplasmic_target[slot] :
            cell.phenotype.target_nuclear * cell.phenotype.target_ratio;
        const auto motility = view.motility_or_zero(slot);
        for (int axis = 0; axis < 3; ++axis)
        {
            cell.motility[axis] = motility.axes[axis];
            cell.previous_velocity[axis] = state.previous_velocity[axis];
            cell.orientation[axis] = view.orientation ? view.orientation[slot].axes[axis] : real(0);
            cell.bias_direction[axis] = view.bias_direction ? view.bias_direction[slot].axes[axis]
                                                           : view.types[state.type].motility.bias_direction[axis];
        }
        for (unsigned int d = 0; d < resident_death_models; ++d)
            cell.death_rates[d] = resident_death_rate(view, slot, d);
    });
}

// Hashing only proposes a match. A collision with a different state gets
// its own complete record, and a high-entropy snapshot uses the full path.
static KOKKOS_FUNCTION unsigned int snapshot_bucket(const resident_cell_state& cell, unsigned int mask, bool dense_volume)
{
    auto bits = Kokkos::bit_cast<std::uint64_t>(static_cast<double>(cell.elapsed));
    if (!dense_volume)
        bits ^= Kokkos::bit_cast<std::uint64_t>(static_cast<double>(cell.total_volume));
    return mix_random_bits(static_cast<std::uint64_t>(bits) ^
        (static_cast<std::uint64_t>(cell.type) << 32) ^ cell.phase) & mask;
}

static void resident_snapshot_representatives(std::size_t work_items, resident_view view, unsigned int* representatives,
                                                         unsigned int mask, bool dense_volume)
{
    Kokkos::parallel_for("resident_snapshot_representatives", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<unsigned int>(flat);
        if (slot < view.control->count)
            Kokkos::atomic_fetch_min(representatives + snapshot_bucket(view.cells[slot], mask, dense_volume), slot);
    });
}

template<class T>
static KOKKOS_FUNCTION bool same_snapshot_bits(const T& a, const T& b)
{
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(std::uint32_t) == 0);
    constexpr auto words = sizeof(T) / sizeof(std::uint32_t);
    std::uint32_t left[words], right[words];
    memcpy(left, &a, sizeof(T));
    memcpy(right, &b, sizeof(T));
    for (unsigned int i = 0; i < words; ++i)
        if (left[i] != right[i])
            return false;
    return true;
}

// Every input to the shared columns is either a type property or compared
// here. Compare the bits so that even a change in the sign of zero survives.
struct snapshot_profiles
{
    resident_view view;
    const unsigned int* representatives;
    unsigned int mask;
    bool dense_volume;

    KOKKOS_FUNCTION unsigned int representative(unsigned int slot) const
    {
        const auto& cell = view.cells[slot];
        const auto first = representatives[snapshot_bucket(cell, mask, dense_volume)];
        const auto& base = view.cells[first];
        if (slot == first || cell.type != base.type || cell.phase != base.phase || cell.death != base.death ||
            !same_snapshot_bits(cell.elapsed, base.elapsed) ||
            (view.slot_profiles && !same_snapshot_bits(view.slot_profiles[slot], view.slot_profiles[first])) ||
            (view.nuclear_target && !same_snapshot_bits(view.nuclear_target[slot], view.nuclear_target[first])) ||
            (!dense_volume && (!same_snapshot_bits(cell.total_volume, base.total_volume) ||
                                !same_snapshot_bits(view.volume(slot), view.volume(first)))) ||
            (view.damage && !same_snapshot_bits(view.damage[slot], view.damage[first])) ||
            (view.calcified && !same_snapshot_bits(view.calcified[slot], view.calcified[first])) ||
            (view.geometry_type && view.geometry_type[slot] != view.geometry_type[first]) ||
            (view.nuclei && view.nuclei[slot] != view.nuclei[first]) ||
            (view.cytoplasmic_target && !same_snapshot_bits(view.cytoplasmic_target[slot], view.cytoplasmic_target[first])) ||
            (view.bias_direction && !same_snapshot_bits(view.bias_direction[slot], view.bias_direction[first])) ||
            (view.migration_speed && !same_snapshot_bits(view.migration_speed[slot], view.migration_speed[first])))
            return slot;
        for (unsigned int s = 0; s < view.rates.width; ++s)
            if (view.rates.column(s) && !same_snapshot_bits(resident_secretion_rate(view, slot, s), resident_secretion_rate(view, first, s)))
                return slot;
        return first;
    }

    KOKKOS_FUNCTION bool operator()(unsigned int slot) const { return representative(slot) == slot; }
};

static void resident_map_profiles(std::size_t work_items, snapshot_profiles profiles, const unsigned int* selected,
                                             unsigned int size, unsigned int* indices)
{
    Kokkos::parallel_for("resident_map_profiles", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = static_cast<unsigned int>(flat);
        if (slot >= profiles.view.control->count)
            return;
        // The prefix scan preserves slot order, so this index is reproducible even when
        // several blocks compete to choose the first cell in the same bucket.
        const auto target = profiles.representative(slot);
        unsigned int lower = 0, upper = size;
        while (lower < upper)
        {
            const auto mid = lower + (upper - lower) / 2;
            if (selected[mid] < target)
                lower = mid + 1;
            else
                upper = mid;
        }
        indices[slot] = lower;
    });
}

static void resident_project_snapshot(std::size_t work_items, resident_view view, resident_snapshot_row* output,
                                                unsigned int offset, unsigned int rows)
{
    Kokkos::parallel_for("resident_project_snapshot", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = flat;
        if (row >= rows)
            return;
        const auto slot = offset + row;
        const auto& cell = view.cells[slot];
        auto& record = output[row];
        record.id = cell.id;
        record.type = view.types[cell.type].id;
        const auto motility = view.motility_or_zero(slot);
        for (unsigned int axis = 0; axis < 3; ++axis)
        {
            record.position[axis] = view.frame.world(view.locations[slot].position[axis], axis);
            record.orientation[axis] = view.orientation[slot].axes[axis];
            record.motility[axis] = motility.axes[axis];
        }
        record.pressure = view.pressure[slot];
        for (unsigned int d = 0; d < resident_death_models; ++d)
            record.death_rates[d] = resident_death_rate(view, slot, d);
        record.radius = cell.radius;
    });
}

// MAT v4 caps saved populations at INT32_MAX. Reuse the idle bin buffers
// as packed 32-bit profile and CSR words regardless of the runtime slot width.
static unsigned int* snapshot_words(cell_slot* buffer)
{
    return reinterpret_cast<unsigned int*>(buffer);
}

static unsigned int snapshot_count(cell_slot rows)
{
    if (rows > std::numeric_limits<std::int32_t>::max())
        throw std::length_error("MAT v4 snapshots cannot store more than 2147483647 rows");
    return static_cast<unsigned int>(rows);
}

static unsigned int select_profiles(gpu_resident_cells& p, unsigned int count, snapshot_profiles profiles)
{
    fill_bytes(snapshot_words(p.bin_keys), 0xff, (profiles.mask + 1) * sizeof(unsigned int));
    resident_snapshot_representatives(static_cast<std::size_t>(resident_blocks(count)) * resident_block,
        p.view, snapshot_words(p.bin_keys), profiles.mask, profiles.dense_volume);
    select_rows<unsigned int>(nullptr, snapshot_words(p.moved_slots), p.moved_count.data(), count, profiles);
    cell_slot selected = 0;
    download_bytes(&selected, p.moved_count.data(), sizeof(selected));
    return snapshot_count(selected);
}

static unsigned int resident_select_snapshot_rows(gpu_resident_cells& p, resident_snapshot& snapshot, unsigned int count)
{
    // Reuse the two key buffers. Neither is live between index construction
    // and the next step, and contact capture keeps its own sorted geometry.
    if (p.sheet.enabled() || !p.compact_snapshots || !p.capture_contacts || p.view.custom_width || p.view.attacks || p.view.rule_state.rate_width ||
        p.view.substrate_profiles || p.view.affinity_profiles || p.view.attachment_limits || p.view.internalized_substrates ||
        p.view.metabolism.width || p.view.intracellular || p.view.chemistry || p.view.buffer.enabled() ||
        p.view.biosynthesis.enabled() || p.view.hypoxia || p.view.lineage || p.view.plate ||
        !p.view.orientation || !p.view.pressure ||
        count < resident_transfer_rows)
        return 0;
    const auto buckets = std::bit_floor(count / 2);
    snapshot_profiles profiles{p.view, snapshot_words(p.bin_keys), buckets - 1, false};
    auto selected = select_profiles(p, count, profiles);
    // Many distinct volume histories can share the same behavior. When
    // downloading their records costs more than the three volume inputs,
    // try making those inputs dense and retain all six derived columns.
    if (selected * sizeof(resident_cell) > count * sizeof(resident_snapshot_volume))
    {
        profiles.dense_volume = true;
        selected = select_profiles(p, count, profiles);
    }
    if (p.report_phase_times)
        std::clog << "Snapshot profiles " << selected << " of " << count
                  << " dense volume " << profiles.dense_volume << '\n';
    if (selected > count / 4)
        return 0;
    if (selected == 1)
    {
        snapshot.profile_indices.assign(count, 0);
        snapshot.dense_volume = profiles.dense_volume;
        return selected;
    }
    // The second half of the bucket buffer can always hold the compact
    // list of representatives. This frees the other key array for indices.
    auto* slots = snapshot_words(p.bin_keys) + buckets;
    copy_device(slots, snapshot_words(p.moved_slots), selected * sizeof(unsigned int));
    resident_map_profiles(static_cast<std::size_t>(resident_blocks(count)) * resident_block, profiles, slots, selected, snapshot_words(p.moved_slots));
    snapshot.profile_indices.resize(count);
    download_bytes(snapshot.profile_indices.data(), snapshot_words(p.moved_slots),
                          count * sizeof(unsigned int));
    snapshot.dense_volume = profiles.dense_volume;
    return selected;
}

// The index and event phases have finished on this execution space.
// Reuse their key buffer for snapshot staging.
template<class Row>
struct snapshot_staging
{
    device_buffer<Row> small_batch;
    Row* pointer;
    unsigned int size;

    [[nodiscard]] Row* data() const noexcept { return pointer; }

    snapshot_staging(gpu_resident_cells& p, unsigned int count)
    {
        const auto available = p.view.capacity * sizeof(cell_slot) / sizeof(Row);
        const auto limit = std::min(resident_transfer_rows, count);
        if (available < std::min(1024u, limit))
        {
            small_batch.reserve(limit);
            pointer = small_batch.data();
            size = limit;
        }
        else
        {
            pointer = reinterpret_cast<Row*>(p.moved_slots);
            size = std::min<std::size_t>(available, limit);
        }
    }
};

static void resident_project_volumes(std::size_t work_items, resident_view view, resident_snapshot_volume* output,
                                               unsigned int offset, unsigned int rows)
{
    Kokkos::parallel_for("resident_project_volumes", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = flat;
        if (row >= rows)
            return;
        const auto& v = view.volume(offset + row);
        output[row] = {view.cells[offset + row].total_volume, v.nuclear, v.fluid};
    });
}

template<class Row>
static void resident_download_projection(gpu_resident_cells& p, unsigned int first, std::span<Row> output)
{
    const auto count = static_cast<unsigned int>(output.size());
    snapshot_staging<Row> staging(p, count);
    for (unsigned int offset = 0; offset < count;)
    {
        const auto rows = std::min(staging.size, count - offset);
        if constexpr (std::is_same_v<Row, resident_snapshot_row>)
            resident_project_snapshot(static_cast<std::size_t>(resident_blocks(rows)) * resident_block, p.view, staging.data(), first + offset, rows);
        else
            resident_project_volumes(static_cast<std::size_t>(resident_blocks(rows)) * resident_block, p.view, staging.data(), first + offset, rows);
        download_bytes(output.data() + offset, staging.data(), rows * sizeof(Row));
        offset += rows;
    }
}

void read_projected_rows(gpu_resident_cells& p, unsigned int offset,
                         std::span<resident_snapshot_row> rows, std::span<resident_snapshot_volume> volumes)
{
    // A projection belongs to the captured frame. Spare slots may have
    // addresses but no physical pages, and old frames expire on advance.
    if (offset > p.projected_count || rows.size() > p.projected_count - offset ||
        (!volumes.empty() && volumes.size() != rows.size()))
        throw std::invalid_argument("Invalid snapshot row range");
    resident_download_projection(p, offset, rows);
    if (!volumes.empty())
        resident_download_projection(p, offset, volumes);
}

static void capture_secretion(gpu_resident_cells& p, resident_snapshot& snapshot,
                               const unsigned int* selected, unsigned int records)
{
    snapshot.secretion_rates.resize(p.secretion_columns.size());
    if (!records || p.secretion_columns.empty()) return;
    for (unsigned int field = 0; field < p.secretion_columns.size(); ++field)
    {
        const auto* rates = p.secretion_columns[field].values;
        if (!rates) continue;
        auto& saved = snapshot.secretion_rates[field];
        saved.resize(records);
        if (!selected)
        {
            download_bytes(saved.data(), rates, records * sizeof(real));
            continue;
        }
        snapshot_staging<real> staging(p, records);
        auto* output = staging.data();
        for (unsigned int offset = 0; offset < records;)
        {
            const auto rows = std::min(staging.size, records - offset);
            Kokkos::parallel_for("selected_secretion", RowRange(ExecutionSpace{}, 0, rows),
                KOKKOS_LAMBDA(std::size_t i) { output[i] = rates[selected[offset + i]]; });
            download_bytes(saved.data() + offset, output, rows * sizeof(real));
            offset += rows;
        }
    }
}

static void resident_capture_cell_records(gpu_resident_cells& p, resident_snapshot& snapshot,
                                          unsigned int count, unsigned int selected_count)
{
    // With one profile the first row is its representative. No index list was built.
    const auto* selected = selected_count > 1 ? snapshot_words(p.bin_keys) + std::bit_floor(count / 2) : nullptr;
    const auto records = selected_count ? selected_count : count;
    snapshot.cells.resize(records);
    capture_secretion(p, snapshot, selected, records);
    if (records)
    {
        snapshot_staging<resident_cell> staging(p, records);
        for (unsigned int offset = 0; offset < records; )
        {
            const auto rows = std::min(staging.size, records - offset);
            resident_read_cells(static_cast<std::size_t>(resident_blocks(rows)) * resident_block, p.view, staging.data(), offset, rows, selected);
            const auto bytes = rows * sizeof(resident_cell);
            download_bytes(snapshot.cells.data() + offset, staging.data(), bytes);
            offset += rows;
        }
    }
    if (!selected_count || p.view.well.grid)
    {
        snapshot.locations.resize(count);
        if (count)
            download_bytes(snapshot.locations.data(), p.view.locations,
                                  count * sizeof(*p.view.locations));
    }
    if (p.view.custom_width)
    {
        snapshot.custom_values.resize(static_cast<std::size_t>(count) * p.view.custom_width);
        if (count)
            download_bytes(snapshot.custom_values.data(), p.view.custom_values,
                                  snapshot.custom_values.size() * sizeof(real));
    }
    if (p.attacks.data())
    {
        snapshot.attacks.resize(count);
        p.attacks.download(snapshot.attacks);
    }
    if (p.snapshot_rule_layout && count)
    {
        const auto rates = p.view.rule_state.saved_rates(count);
        snapshot.rule_rates.layout = p.snapshot_rule_layout;
        snapshot.rule_rates.width = p.view.rule_state.rate_width;
        snapshot.rule_rates.values.resize(rates.size());
        download_bytes(snapshot.rule_rates.values.data(), rates.data(), rates.size_bytes());
    }
    if (p.view.spring_degree)
    {
        std::vector<unsigned int> degrees(count);
        p.spring_counts.download(degrees);
        std::vector<cell_slot> targets(static_cast<std::size_t>(count) * p.view.spring_degree);
        p.spring_targets.download(targets);
        snapshot.spring_offsets.push_back(0);
        for (unsigned int slot = 0; slot < count; ++slot)
        {
            const auto start = targets.begin() + static_cast<std::size_t>(slot) * p.view.spring_degree;
            if (snapshot.springs.size() + degrees[slot] > std::numeric_limits<unsigned int>::max())
                throw std::length_error("Too many springs in resident CUDA snapshot");
            snapshot.springs.insert(snapshot.springs.end(), start, start + degrees[slot]);
            snapshot.spring_offsets.push_back(snapshot.springs.size());
        }
    }
}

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

static void resident_capture_contacts(gpu_resident_cells& p, resident_snapshot& snapshot, unsigned int count)
{
    if (!count || !p.capture_contacts || p.mechanics_epoch == 0)
    {
        snapshot.contacts.clear();
        return;
    }

    // Pair inputs and contact counts hold the last mechanics pass. Rows may
    // have been appended or removed in a later phenotype-only step.
    std::vector<cell_slot> contact_count(1);
    p.contact_population.download(contact_count);
    const auto previous_count = snapshot_count(contact_count.front());
    std::vector<unsigned int> counts(previous_count);
    if (previous_count)
        download_bytes(counts.data(), p.contact_counts, previous_count * sizeof(unsigned int));
    snapshot.contact_offsets.assign(previous_count + 1, 0);
    for (unsigned int row = 0; row < previous_count; ++row)
    {
        const auto end = static_cast<std::uint64_t>(snapshot.contact_offsets[row]) + counts[row];
        if (end > std::numeric_limits<unsigned int>::max())
            throw std::length_error("Too many contacts in resident CUDA snapshot");
        snapshot.contact_offsets[row + 1] = static_cast<unsigned int>(end);
    }
    resize_capture(snapshot.contacts, snapshot.contact_offsets.back());
    if (snapshot.contacts.empty())
        return;
    // The two radix buffers are free after the profile download. Reuse one
    // for the CSR offsets and the other for whole rows of edges. A cell can
    // have at most capacity - 1 distinct neighbors, so every row fits.
    const auto& offsets = snapshot.contact_offsets;
    upload_bytes(snapshot_words(p.bin_keys), offsets.data(), offsets.size() * sizeof(unsigned int));
    resident_pair_view view{p.motion.mechanics_grid, p.pairs.data(), p.contact_locations.data(), p.centers.data(),
        p.voxel_reach.data(), p.mechanics_index.ranges, p.mechanics_index.sorted_slots, p.neighbor_offsets.data(), p.neighbors.data(), p.affinities.data(), nullptr,
        p.types_count, p.contact_heads.data(), p.contact_members.data(), p.maximum_extent.data(), p.view.types, p.type_pair_strengths.data()};
    view.saved_reach = p.contact_reach;
    view.axial = p.contact_axial;
    snapshot.contact_ids.resize(previous_count);
    download_bytes(snapshot.contact_ids.data(), p.contact_ids, previous_count * sizeof(gpu_cell_id));
    const auto blocks = resident_blocks(previous_count);
    for (unsigned int first = 0; first < previous_count;)
    {
        const auto limit = static_cast<std::size_t>(offsets[first]) + p.view.capacity;
        const auto last = std::upper_bound(offsets.begin() + first, offsets.end(), limit);
        const auto end = static_cast<unsigned int>(last - offsets.begin() - 1);
        if (first == end)
            throw std::logic_error("Contact row exceeds population capacity");
        if (p.implicit_mechanics_bins)
            with_spatial_cells(p, [&](const auto* cells) {
                auto geometry = resident_fine_pairs(p, p.sorted_positions, cells);
                geometry.rule_rates = {};
                geometry.affinity_overrides = nullptr;
                geometry.saved_reach = p.contact_reach;
                write_pair_contacts<true>(static_cast<std::size_t>(blocks) * resident_block,
                    geometry, previous_count, snapshot_words(p.bin_keys), snapshot_words(p.moved_slots), first, end);
            });
        else
            write_pair_contacts(static_cast<std::size_t>(blocks) * resident_block, view, previous_count, snapshot_words(p.bin_keys), snapshot_words(p.moved_slots), first, end);
        const auto bytes = (offsets[end] - offsets[first]) * sizeof(unsigned int);
        download_bytes(snapshot.contacts.data() + offsets[first], snapshot_words(p.moved_slots), bytes);
        first = end;
    }
}

void capture_resident_cells(gpu_resident_cells& p, resident_snapshot& snapshot, std::size_t buffered_rows,
                            std::span<const resident_type> types)
{
    const auto count = snapshot_count(resident_cell_count(p));
    snapshot.frame = p.view.frame;
    snapshot.medium_changes_applied = medium_schedule_cursor(p.field);
    snapshot.fluid = p.field.liquid.capture();
    snapshot.gas_net_fmol = p.field.column.net_fmol();
    p.field.chemistry.capture(snapshot.extracellular);
    snapshot.substrate_profiles = p.snapshot_substrate_profiles;
    snapshot.affinity_profiles = p.snapshot_affinity_profiles;
    if (count > p.columns.row_limit())
        throw std::logic_error("Snapshot exceeds backed cell rows");
    if (p.view.internalized_substrates)
    {
        snapshot.internalized_substrates.resize(static_cast<std::size_t>(count) * p.view.substrates_count);
        download_bytes(snapshot.internalized_substrates.data(), p.view.internalized_substrates,
                       snapshot.internalized_substrates.size() * sizeof(real));
    }
    else
        snapshot.internalized_substrates.clear();
    const auto& pools = p.view.intracellular;
    snapshot.intracellular_substrates.resize(static_cast<std::size_t>(count) * pools.width);
    if (!snapshot.intracellular_substrates.empty())
        download_bytes(snapshot.intracellular_substrates.data(), pools.amounts,
                       snapshot.intracellular_substrates.size() * sizeof(real));
    snapshot.chemical_pool_names = p.chemical_pool_names;
    const auto& chemistry = p.view.chemistry;
    snapshot.chemical_amounts.resize(static_cast<std::size_t>(count) * chemistry.width);
    if (!snapshot.chemical_amounts.empty())
        download_bytes(snapshot.chemical_amounts.data(), chemistry.amounts, snapshot.chemical_amounts.size() * sizeof(real));
    snapshot.chemical_flux_names = p.chemical_flux_names;
    snapshot.chemical_fluxes.resize(static_cast<std::size_t>(count) * chemistry.flux_width);
    if (!snapshot.chemical_fluxes.empty())
        download_bytes(snapshot.chemical_fluxes.data(), chemistry.fluxes, snapshot.chemical_fluxes.size() * sizeof(chemical_flux));
    snapshot.lesion_columns = p.lesion_columns;
    snapshot.lesion_counts.resize(static_cast<std::size_t>(count) * chemistry.lesion_width);
    if (!snapshot.lesion_counts.empty())
        download_bytes(snapshot.lesion_counts.data(), chemistry.lesions,
                       snapshot.lesion_counts.size() * sizeof(lesion_value));
    snapshot.locus_names = p.locus_names;
    snapshot.chromatin.resize(static_cast<std::size_t>(count) * chemistry.locus_width);
    if (!snapshot.chromatin.empty())
        download_bytes(snapshot.chromatin.data(), chemistry.chromatin, snapshot.chromatin.size() * sizeof(chromatin_state));
    snapshot.production_variation_targets = p.production_variation_targets;
    snapshot.production_variation.resize(static_cast<std::size_t>(count) * chemistry.variation_width);
    if (!snapshot.production_variation.empty())
        download_bytes(snapshot.production_variation.data(), chemistry.variation,
                       snapshot.production_variation.size() * sizeof(production_variation_state));
    snapshot.chemical_removed.resize(chemistry.removed_width());
    if (!snapshot.chemical_removed.empty())
        download_bytes(snapshot.chemical_removed.data(), chemistry.removed, snapshot.chemical_removed.size() * sizeof(double));
    snapshot.tracks_mitosis = chemistry.mitosis != nullptr;
    snapshot.mitosis.resize(snapshot.tracks_mitosis ? count : 0);
    if (!snapshot.mitosis.empty())
        download_bytes(snapshot.mitosis.data(), chemistry.mitosis, snapshot.mitosis.size() * sizeof(mitotic_progression));
    snapshot.tracks_replication = chemistry.replication != nullptr;
    snapshot.replication.resize(snapshot.tracks_replication ? count : 0);
    if (!snapshot.replication.empty())
        download_bytes(snapshot.replication.data(), chemistry.replication, snapshot.replication.size() * sizeof(replication_state));
    snapshot.tracks_damage = chemistry.damage != nullptr;
    snapshot.dna_damage.resize(snapshot.tracks_damage ? count : 0);
    if (!snapshot.dna_damage.empty())
        download_bytes(snapshot.dna_damage.data(), chemistry.damage, snapshot.dna_damage.size() * sizeof(dna_damage_state));
    snapshot.gates_entry = chemistry.checkpoints != nullptr;
    snapshot.checkpoints.resize(snapshot.gates_entry ? count : 0);
    if (!snapshot.checkpoints.empty())
        download_bytes(snapshot.checkpoints.data(), chemistry.checkpoints, snapshot.checkpoints.size() * sizeof(molecular_checkpoint));
    static_assert(sizeof(protein_growth_state) == sizeof(real) && sizeof(maintenance_history) == sizeof(real));
    snapshot.tracks_protein_growth = chemistry.growth != nullptr;
    snapshot.tracks_maintenance = chemistry.maintenance != nullptr;
    snapshot.pending_solid.resize(snapshot.tracks_protein_growth ? count : 0);
    snapshot.maintenance_history.resize(snapshot.tracks_maintenance ? count : 0);
    if (!snapshot.pending_solid.empty())
        download_bytes(snapshot.pending_solid.data(), chemistry.growth, count * sizeof(real));
    if (!snapshot.maintenance_history.empty())
        download_bytes(snapshot.maintenance_history.data(), chemistry.maintenance, count * sizeof(real));
    snapshot.tracks_contacts = chemistry.membrane_contacts != nullptr;
    snapshot.membrane_contacts.resize(snapshot.tracks_contacts ? count : 0);
    if (!snapshot.membrane_contacts.empty())
        download_bytes(snapshot.membrane_contacts.data(), chemistry.membrane_contacts, count * sizeof(unsigned int));
    snapshot.tracks_forks = chemistry.forks != nullptr;
    snapshot.tracks_labels = chemistry.labels != nullptr;
    snapshot.labels.resize(snapshot.tracks_labels ? count : 0);
    if (!snapshot.labels.empty())
        download_bytes(snapshot.labels.data(), chemistry.labels, count * sizeof(fork_label));
    snapshot.tracks_response = chemistry.response != nullptr;
    snapshot.response.resize(snapshot.tracks_response ? count : 0);
    if (!snapshot.response.empty())
        download_bytes(snapshot.response.data(), chemistry.response, count * sizeof(fork_response_state));
    snapshot.tracks_handoff = chemistry.handoff != nullptr;
    snapshot.handoff.resize(snapshot.tracks_handoff ? count : 0);
    if (!snapshot.handoff.empty())
        download_bytes(snapshot.handoff.data(), chemistry.handoff, count * sizeof(fork_handoff_state));
    snapshot.tracks_dormant_origins = chemistry.dormant_origins != nullptr;
    snapshot.dormant_origins.resize(snapshot.tracks_dormant_origins ? count : 0);
    if (!snapshot.dormant_origins.empty())
        download_bytes(snapshot.dormant_origins.data(), chemistry.dormant_origins, count * sizeof(real));
    snapshot.tracks_fork_recovery = chemistry.fork_recovery != nullptr;
    snapshot.fork_recovery.resize(snapshot.tracks_fork_recovery ? count : 0);
    if (!snapshot.fork_recovery.empty())
        download_bytes(snapshot.fork_recovery.data(), chemistry.fork_recovery, count * sizeof(fork_recovery_state));
    snapshot.fork_profiles = p.fork_profiles;
    snapshot.forks.resize(snapshot.tracks_forks ? count : 0);
    if (!snapshot.forks.empty())
        download_bytes(snapshot.forks.data(), chemistry.forks, snapshot.forks.size() * sizeof(replication_forks));
    snapshot.tracks_apoptosis = chemistry.apoptosis != nullptr;
    snapshot.apoptosis.resize(snapshot.tracks_apoptosis ? count : 0);
    if (!snapshot.apoptosis.empty())
        download_bytes(snapshot.apoptosis.data(), chemistry.apoptosis, snapshot.apoptosis.size() * sizeof(intrinsic_apoptosis));
    snapshot.membrane_release.resize(p.membrane_layout.size());
    snapshot.membrane_transfer.resize(p.membrane_layout.size());
    for (std::size_t i = 0; i < p.membrane_layout.size(); ++i)
    {
        snapshot.membrane_release[i] = p.membrane_layout[i].release;
        snapshot.membrane_transfer[i] = p.membrane_layout[i].transfer;
    }
    if (p.view.atp_rates.enabled())
    {
        snapshot.tracks_atp = true;
        snapshot.atp_rates.resize(static_cast<std::size_t>(count) * resident_atp_columns);
        device_buffer<real> staging;
        staging.reserve(static_cast<std::size_t>(atp_projection_rows) * resident_atp_columns);
        for (unsigned int offset = 0; offset < count; offset += atp_projection_rows)
        {
            const auto rows = std::min<unsigned int>(atp_projection_rows, count - offset);
            materialize_atp_rows(p.view, offset, rows, staging.data());
            download_bytes(snapshot.atp_rates.data() + static_cast<std::size_t>(offset) * resident_atp_columns,
                           staging.data(), static_cast<std::size_t>(rows) * resident_atp_columns * sizeof(real));
        }
    }
    else
    {
        snapshot.tracks_atp = false;
        snapshot.atp_rates.clear();
    }
    if (p.view.buffer.enabled())
    {
        snapshot.tracks_buffer = true;
        snapshot.buffer_ph.resize(count);
        download_bytes(snapshot.buffer_ph.data(), p.view.buffer.data(), snapshot.buffer_ph.size() * sizeof(real));
    }
    else
    {
        snapshot.tracks_buffer = false;
        snapshot.buffer_ph.clear();
    }
    if (p.view.biosynthesis.enabled())
    {
        snapshot.tracks_biosynthesis = true;
        snapshot.biosynthesis_rates.resize(static_cast<std::size_t>(count) * resident_biosynthesis_columns);
        download_bytes(snapshot.biosynthesis_rates.data(), p.view.biosynthesis.data(),
                       snapshot.biosynthesis_rates.size() * sizeof(real));
    }
    else
    {
        snapshot.tracks_biosynthesis = false;
        snapshot.biosynthesis_rates.clear();
    }
    snapshot.tracks_spreading = p.view.footprints != nullptr;
    snapshot.coating = p.coating;
    if (snapshot.tracks_spreading)
    {
        snapshot.footprints.resize(count);
        if (count) download_bytes(snapshot.footprints.data(), p.view.footprints, count * sizeof(cell_footprint));
    }
    snapshot.tracks_plate = p.view.plate != nullptr;
    snapshot.tracks_vertical = p.contact_axial != nullptr;
    snapshot.tracks_extrusion = p.view.extrusion != nullptr;
    if (snapshot.tracks_extrusion)
    {
        snapshot.extrusion.resize(count);
        if (count) download_bytes(snapshot.extrusion.data(), p.view.extrusion, count * sizeof(live_extrusion));
    }
    if (snapshot.tracks_plate)
    {
        snapshot.plate.resize(count);
        if (count) download_bytes(snapshot.plate.data(), p.view.plate, count * sizeof(plate_attachment));
    }
    snapshot.tracks_hypoxia = bool(p.view.hypoxia);
    snapshot.tracks_lineage = bool(p.view.lineage);
    if (snapshot.tracks_hypoxia)
    {
        snapshot.hypoxia_memory.resize(count);
        download_bytes(snapshot.hypoxia_memory.data(), p.view.hypoxia.values, count * sizeof(real));
    }
    if (snapshot.tracks_lineage)
    {
        snapshot.ancestry.resize(count);
        download_bytes(snapshot.ancestry.data(), p.view.lineage.ancestry, count * sizeof(lineage_entry));
    }
    snapshot.metabolic_columns = p.metabolic_columns;
    snapshot.metabolic_rates.resize(static_cast<std::size_t>(count) * p.view.metabolism.width);
    if (!snapshot.metabolic_rates.empty())
        download_bytes(snapshot.metabolic_rates.data(), p.view.metabolism.values,
                       snapshot.metabolic_rates.size() * sizeof(real));
    const auto selected = resident_select_snapshot_rows(p, snapshot, count);
    p.projected_count = selected ? count : 0;
    const bool dense_volume = snapshot.dense_volume;
    const bool stream = selected && count > buffered_rows;
    if (!selected || stream)
        snapshot.projected = std::vector<resident_snapshot_row>{};
    if (!dense_volume || stream)
        snapshot.volumes = std::vector<resident_snapshot_volume>{};

    // Populate host pages while the device supplies the exceptional rows and
    // contact graph. Only the main thread submits GPU work.
    std::future<void> prepare_rows;
    if (selected)
        prepare_rows = std::async(std::launch::async, [&snapshot, count, dense_volume, stream] {
            if (stream)
            {
                snapshot.streamed_ids.resize(count);
                return;
            }
            resize_capture(snapshot.projected, count);
            if (dense_volume)
                resize_capture(snapshot.volumes, count);
        });
    resident_capture_cell_records(p, snapshot, count, selected);
    snapshot.measure_sheet(p.sheet, p.motion.mechanics_grid, types,
                           snapshot.affinity_profiles ? std::span(*snapshot.affinity_profiles) : std::span<const real>{});
    resident_capture_contacts(p, snapshot, count);
    if (selected)
    {
        prepare_rows.get();
        if (!stream)
            read_projected_rows(p, 0, snapshot.projected, snapshot.volumes);
    }
}
} // namespace BioFVM
