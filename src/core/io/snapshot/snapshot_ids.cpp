#include "io/snapshot/snapshot_cells.h"
#include "simulation/population/snapshot.h"
#include "io/snapshot/binary_file.h"
#include "snapshot_projection.h"
#include "io/snapshot/snapshot_paths.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace PhysiCell
{
Snapshot_Id_Files write_snapshot_ids(const std::string& base, const BioFVM::resident_snapshot& snapshot)
{
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(BioFVM::gpu_cell_id) == 8);
    constexpr std::size_t batch_size = 8192;

    Snapshot_Id_Files files{.cells = snapshot_paths::path(base, snapshot_paths::File::ids)};
    Binary_File ids(files.cells);
    std::vector<BioFVM::gpu_cell_id> id_batch(batch_size);
    for (std::size_t first = 0; first < snapshot.size();)
    {
        const auto count = std::min(batch_size, snapshot.size() - first);
        for (std::size_t i = 0; i < count; ++i)
            id_batch[i] = snapshot.id(first + i);
        ids.write(std::span<const BioFVM::gpu_cell_id>(id_batch.data(), count));
        first += count;
    }
    ids.finish();

    if (snapshot.attacks.records.empty())
        return files;
    if (snapshot.attacks.records.size() != snapshot.size())
        throw std::logic_error("Incomplete snapshot attack IDs");

    const auto attack_id = [&](std::size_t row) -> std::optional<BioFVM::gpu_cell_id> {
        const auto target = snapshot.attacks.records[row].target;
        if (target == BioFVM::gpu_no_contact)
            return std::nullopt;
        if (target >= snapshot.size())
            throw std::logic_error("Invalid snapshot attack target");
        return snapshot.id(target);
    };
    for (std::size_t row = 0; row < snapshot.size(); ++row)
        if (const auto id = attack_id(row); id && *id > max_exact_snapshot_id)
            ++files.attack_target_count;
    if (!files.attack_target_count)
        return files;

    files.attack_targets = snapshot_paths::path(base, snapshot_paths::File::attack_target_ids);
    using Attack_Id_Record = std::array<std::uint32_t, 3>;
    static_assert(sizeof(Attack_Id_Record) == 12);
    Binary_File attack_targets(files.attack_targets);
    std::vector<Attack_Id_Record> record_batch(batch_size);
    std::size_t records = 0;
    const auto flush = [&] {
        if (records)
            attack_targets.write(std::span<const Attack_Id_Record>(record_batch.data(), records));
        records = 0;
    };
    for (std::size_t row = 0; row < snapshot.size(); ++row)
    {
        const auto id = attack_id(row);
        if (!id || *id <= max_exact_snapshot_id)
            continue;
        record_batch[records++] = {static_cast<std::uint32_t>(row), static_cast<std::uint32_t>(*id),
                                   static_cast<std::uint32_t>(*id >> 32)};
        if (records == record_batch.size())
            flush();
    }
    flush();
    attack_targets.finish();
    return files;
}
} // namespace PhysiCell
