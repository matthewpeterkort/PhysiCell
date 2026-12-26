#include "snapshot.h"
#include "simulation/population/snapshot.h"
#include "binary_file.h"
#include "io/snapshot/snapshot_paths.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace PhysiCell
{
using namespace BioFVM;

namespace
{
constexpr auto missing_row = std::numeric_limits<unsigned int>::max();

class Snapshot_Contact_Rows
{
    static constexpr auto absent = missing_row - 1;
    std::vector<unsigned int> dense;
    std::unordered_map<gpu_cell_id, unsigned int> sparse;

    unsigned int lookup(gpu_cell_id id) const
    {
        if (!dense.empty())
            return id < dense.size() ? dense[id] : absent;
        const auto entry = sparse.find(id);
        return entry == sparse.end() ? absent : entry->second;
    }

public:
    explicit Snapshot_Contact_Rows(const resident_snapshot& snapshot)
    {
        const auto cells = snapshot.size();
        gpu_cell_id last_id = 0;
        for (std::size_t i = 0; i < cells; ++i)
            last_id = std::max(last_id, snapshot.id(i));
        if (last_id < 2 * cells)
        {
            dense.assign(last_id + 1, absent);
            for (std::size_t i = 0; i < cells; ++i)
                dense[snapshot.id(i)] = missing_row;
            for (unsigned int row = 0; row < snapshot.history.ids.size(); ++row)
            {
                const auto id = snapshot.history.ids[row];
                if (id < dense.size() && dense[id] != absent)
                    dense[id] = row;
            }
        }
        else
        {
            sparse.reserve(cells);
            for (std::size_t i = 0; i < cells; ++i)
                sparse.emplace(snapshot.id(i), missing_row);
            for (unsigned int row = 0; row < snapshot.history.ids.size(); ++row)
            {
                const auto entry = sparse.find(snapshot.history.ids[row]);
                if (entry != sparse.end())
                    entry->second = row;
            }
        }
    }

    bool contains(gpu_cell_id id) const { return lookup(id) != absent; }
    unsigned int row(gpu_cell_id id) const
    {
        const auto entry = lookup(id);
        return entry == absent ? missing_row : entry;
    }
};

bool contacts_aligned(const resident_snapshot& snapshot)
{
    if (snapshot.size() != snapshot.history.ids.size())
        return false;
    for (std::size_t i = 0; i < snapshot.size(); ++i)
        if (snapshot.id(i) != snapshot.history.ids[i])
            return false;
    return true;
}

void write_csr(const std::string& path, const std::vector<unsigned int>& offsets,
               const std::vector<unsigned int>& targets)
{
    static_assert(sizeof(unsigned int) == 4);
    Binary_File file(path);
    file.write(std::span<const unsigned int>(offsets));
    file.write(std::span<const unsigned int>(targets));
    file.finish();
}

// Contacts belong to the last mechanics pass. Match by stable ID when a
// later phenotype step reordered rows, removed cells or added daughters.
void write_remapped_contacts(const std::string& path, const resident_snapshot& snapshot)
{
    const Snapshot_Contact_Rows lookup(snapshot);
    std::vector<unsigned int> current(snapshot.history.ids.size(), missing_row);
    for (unsigned int slot = 0; slot < snapshot.size(); ++slot)
    {
        const auto row = lookup.row(snapshot.id(slot));
        if (row != missing_row)
            current[row] = slot;
    }
    const auto visit = [&](std::size_t slot, const auto& emit) {
        const auto row = lookup.row(snapshot.id(slot));
        if (row == missing_row)
            return;
        for (auto i = snapshot.history.offsets[row]; i < snapshot.history.offsets[row + 1]; ++i)
        {
            const auto target = current[snapshot.history.targets[i]];
            if (target != missing_row)
                emit(target);
        }
    };
    std::vector<unsigned int> offsets(snapshot.size() + 1);
    for (std::size_t slot = 0; slot < snapshot.size(); ++slot)
    {
        offsets[slot + 1] = offsets[slot];
        visit(slot, [&](unsigned int) { ++offsets[slot + 1]; });
    }
    Binary_File file(path);
    file.write(std::span<const unsigned int>(offsets));
    std::vector<unsigned int> batch;
    batch.reserve(65536);
    for (std::size_t slot = 0; slot < snapshot.size(); ++slot)
        visit(slot, [&](unsigned int target) {
            batch.push_back(target);
            if (batch.size() == batch.capacity())
            {
                file.write(std::span<const unsigned int>(batch));
                batch.clear();
            }
        });
    file.write(std::span<const unsigned int>(batch));
    file.finish();
}

constexpr auto id_digits = std::numeric_limits<gpu_cell_id>::digits10 + 1;

// Each worker renders a contiguous set of rows. Limit both rows and edges so
// a dense contact graph does not require a second graph-sized host buffer.
void write_aligned_contacts(Binary_File& file, const resident_snapshot& snapshot)
{
    constexpr std::size_t batch_rows = 32768;
    constexpr std::size_t batch_edges = 262144;
    const auto& offsets = snapshot.history.offsets;
    const auto render = [&](std::size_t first, std::size_t end) {
        const auto limit = (end - first) * (id_digits + 3) +
            static_cast<std::size_t>(offsets[end] - offsets[first]) * (id_digits + 1);
        std::vector<char> text(limit);
        auto* out = text.data();
        for (auto slot = first; slot < end; ++slot)
        {
            if (slot)
                *out++ = '\n';
            out = std::to_chars(out, out + id_digits, snapshot.history.ids[slot]).ptr;
            *out++ = ':';
            *out++ = ' ';
            for (auto i = offsets[slot]; i < offsets[slot + 1]; ++i)
            {
                if (i != offsets[slot])
                    *out++ = ',';
                out = std::to_chars(out, out + id_digits, snapshot.history.ids[snapshot.history.targets[i]]).ptr;
            }
        }
        text.resize(static_cast<std::size_t>(out - text.data()));
        return text;
    };
    std::array<std::future<std::vector<char>>, 4> pending;
    for (std::size_t first = 0; first < snapshot.size();)
    {
        std::size_t used = 0;
        while (used < pending.size() && first < snapshot.size())
        {
            auto end = std::min(snapshot.size(), first + batch_rows);
            if (offsets[end] - offsets[first] > batch_edges)
            {
                const auto limit = static_cast<std::size_t>(offsets[first]) + batch_edges;
                const auto last = std::upper_bound(offsets.begin() + first, offsets.begin() + end, limit);
                end = std::max(first + 1, static_cast<std::size_t>(last - offsets.begin() - 1));
            }
            pending[used++] = std::async(std::launch::async, render, first, end);
            first = end;
        }
        for (std::size_t i = 0; i < used; ++i)
        {
            auto batch = pending[i].get();
            file.write(std::span<const char>(batch));
        }
    }
}

// The attached graph has no edges in the resident model. Other empty graphs
// have exactly the same ID rows, so format each ID once for all of them.
void write_graph_rows(const resident_snapshot& snapshot, Binary_File& file,
                      Binary_File* second, Binary_File* third, bool contacts, bool springs)
{
    std::optional<Snapshot_Contact_Rows> lookup;
    if (contacts)
        lookup.emplace(snapshot);

    constexpr std::size_t buffer_size = std::size_t{256} * 1024;
    std::vector<char> text(buffer_size);
    auto* out = text.data();
    const auto flush = [&] {
        const auto bytes = static_cast<std::size_t>(out - text.data());
        const auto batch = std::span<const char>(text.data(), bytes);
        file.write(batch);
        if (second)
            second->write(batch);
        if (third)
            third->write(batch);
        out = text.data();
    };
    auto* limit = text.data() + buffer_size - id_digits - 3;
    const auto append = [&](gpu_cell_id id) {
        out = std::to_chars(out, out + id_digits, id).ptr;
        if (out >= limit)
            flush();
    };
    for (std::size_t slot = 0; slot < snapshot.size(); ++slot)
    {
        if (slot)
            *out++ = '\n';
        const auto id = snapshot.id(slot);
        append(id);
        *out++ = ':';
        *out++ = ' ';
        if (lookup)
        {
            const auto row = lookup->row(id);
            if (row == missing_row)
                continue;
            bool first = true;
            for (auto i = snapshot.history.offsets[row]; i < snapshot.history.offsets[row + 1]; ++i)
            {
                const auto neighbor = snapshot.history.ids[snapshot.history.targets[i]];
                if (lookup->contains(neighbor))
                {
                    if (!first)
                        *out++ = ',';
                    append(neighbor);
                    first = false;
                }
            }
        }
        if (springs)
        {
            const auto first = snapshot.springs.offsets[slot];
            for (auto i = first; i < snapshot.springs.offsets[slot + 1]; ++i)
            {
                if (i != first)
                    *out++ = ',';
                append(snapshot.id(snapshot.springs.targets[i]));
            }
        }
    }
    if (out != text.data())
        flush();
}
}

Snapshot_Graph_Files write_snapshot_graphs(const resident_snapshot& snapshot,
                                          const std::string& base, Snapshot_Format format)
{
    const bool has_neighbors = !snapshot.history.targets.empty();
    const bool has_springs = !snapshot.springs.targets.empty();
    if (format == Snapshot_Format::compact)
    {
        Snapshot_Graph_Files paths;
        if (has_neighbors)
        {
            paths.neighbors = snapshot_paths::path(base, snapshot_paths::File::neighbors);
            if (contacts_aligned(snapshot))
                write_csr(paths.neighbors, snapshot.history.offsets, snapshot.history.targets);
            else
                write_remapped_contacts(paths.neighbors, snapshot);
        }
        if (has_springs)
        {
            paths.springs = snapshot_paths::path(base, snapshot_paths::File::springs);
            write_csr(paths.springs, snapshot.springs.offsets, snapshot.springs.targets);
        }
        return paths;
    }
    Snapshot_Graph_Files paths{snapshot_paths::path(base, snapshot_paths::File::legacy_neighbors), snapshot_paths::path(base, snapshot_paths::File::legacy_attached),
                               snapshot_paths::path(base, snapshot_paths::File::legacy_springs)};
    Binary_File neighbors(paths.neighbors), attached(paths.attached), springs(paths.springs);
    write_graph_rows(snapshot, attached, has_neighbors ? nullptr : &neighbors,
                     has_springs ? nullptr : &springs, false, false);
    if (has_neighbors)
    {
        if (snapshot.size() >= 65536 && contacts_aligned(snapshot))
            write_aligned_contacts(neighbors, snapshot);
        else
            write_graph_rows(snapshot, neighbors, nullptr, nullptr, true, false);
    }
    if (has_springs)
        write_graph_rows(snapshot, springs, nullptr, nullptr, false, true);
    neighbors.finish();
    attached.finish();
    springs.finish();
    return paths;
}
}
