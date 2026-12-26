#pragma once

#include "simulation/mechanics/contact/records.h"

#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

namespace BioFVM
{
enum class spring_owner : unsigned char
{
    adhesion = 1, attack = 2,
    generic_force = adhesion | attack,
    all = generic_force,
};

class resident_spring_graph
{
    unsigned int* counts{};
    cell_slot* targets{};
    unsigned char* masks{};
    unsigned int degree{};

    PC_HOST_DEVICE cell_slot* edges_at(cell_slot slot) const
    {
        return targets + spring_row_offset(slot, degree);
    }

    PC_HOST_DEVICE unsigned char* owners_at(cell_slot slot) const
    {
        return masks + spring_row_offset(slot, degree);
    }

  public:
    using snapshot_type = spring_snapshot;
    static constexpr bool rebuild_index = false;

    resident_spring_graph() = default;
    resident_spring_graph(unsigned int* rows, cell_slot* edges, unsigned char* owners, unsigned int width)
        : counts(rows), targets(edges), masks(owners), degree(width) {}

    PC_HOST_DEVICE bool enabled() const { return degree != 0; }
    PC_HOST_DEVICE unsigned int width() const { return degree; }
    PC_HOST_DEVICE unsigned int count(cell_slot slot) const { return counts[slot]; }
    PC_HOST_DEVICE const cell_slot* neighbors(cell_slot slot) const { return edges_at(slot); }
    PC_HOST_DEVICE void seed(cell_slot slot) const { if (enabled()) counts[slot] = 0; }
    PC_HOST_DEVICE void divide(cell_slot daughter) const { seed(daughter); }
    PC_HOST_DEVICE bool owned_by(cell_slot slot, unsigned int edge, spring_owner owner) const
    {
        return !masks || (owners_at(slot)[edge] & static_cast<unsigned char>(owner)) != 0;
    }

  private:
    PC_HOST_DEVICE void detach_one(cell_slot source, cell_slot target,
                                   spring_owner owner = spring_owner::all) const
    {
        auto* edges = edges_at(source);
        auto& count = counts[source];
        for (unsigned int i = 0; i < count; ++i)
            if (edges[i] == target)
            {
                if (masks)
                {
                    auto* owners = owners_at(source);
                    owners[i] &= ~static_cast<unsigned char>(owner);
                    if (owners[i])
                        return;
                    owners[i] = owners[count - 1];
                }
                edges[i] = edges[--count];
                return;
            }
    }

  public:
    PC_HOST_DEVICE void detach(cell_slot a, cell_slot b, spring_owner owner) const
    {
        detach_one(a, b, owner);
        detach_one(b, a, owner);
    }

    PC_HOST_DEVICE bool attach(cell_slot a, cell_slot b, spring_owner owner) const
    {
        if (!enabled()) return false;
        auto& degree_a = counts[a];
        auto& degree_b = counts[b];
        auto* edges_a = edges_at(a);
        auto* edges_b = edges_at(b);
        const auto flag = static_cast<unsigned char>(owner);
        for (unsigned int i = 0; i < degree_a; ++i)
            if (edges_a[i] == b)
            {
                if (masks)
                {
                    owners_at(a)[i] |= flag;
                    for (unsigned int j = 0; j < degree_b; ++j)
                        if (edges_b[j] == a)
                        {
                            owners_at(b)[j] |= flag;
                            break;
                        }
                }
                return true;
            }
        if (degree_a == degree || degree_b == degree)
            return false;
        if (masks)
        {
            owners_at(a)[degree_a] = flag;
            owners_at(b)[degree_b] = flag;
        }
        edges_a[degree_a++] = b;
        edges_b[degree_b++] = a;
        return true;
    }

    PC_HOST_DEVICE void disconnect(cell_slot slot) const
    {
        if (!counts)
            return;
        auto* edges = edges_at(slot);
        auto& count = counts[slot];
        while (count > 0)
            detach_one(edges[--count], slot);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (counts)
        {
            const auto count = counts[from];
            const auto* old_edges = edges_at(from);
            auto* new_edges = edges_at(to);
            counts[to] = count;
            for (unsigned int i = 0; i < count; ++i)
            {
                const auto other = new_edges[i] = old_edges[i];
                if (masks)
                    owners_at(to)[i] = owners_at(from)[i];
                auto* neighbors = edges_at(other);
                for (unsigned int edge = 0; edge < counts[other]; ++edge)
                    if (neighbors[edge] == from)
                        neighbors[edge] = to;
            }
        }
    }

  private:
    template<class Archive, class T, class Valid, class Download, class Upload>
    void spring_column(Archive& archive, std::size_t rows, T* column, T unused, Valid valid,
                       Download download, Upload upload) const
    {
        if (!column)
            return;
        constexpr std::size_t batch_bytes = 4u * 1024 * 1024;
        const auto per_batch = std::max<std::size_t>(1, batch_bytes / sizeof(T) / degree);
        std::vector<unsigned int> degrees(std::min(per_batch, rows));
        std::vector<T> values(std::min(per_batch, rows) * degree);
        for (std::size_t start = 0; start < rows; start += per_batch)
        {
            const auto active = std::min(per_batch, rows - start);
            download(degrees.data(), counts + start, active * sizeof(unsigned int));
            const auto bytes = active * degree * sizeof(T);
            auto* chunk = column + start * degree;
            if (!archive.loading())
                download(values.data(), chunk, bytes);
            std::size_t used = 0;
            for (std::size_t i = 0; i < active; ++i)
            {
                if (degrees[i] > degree)
                    throw std::runtime_error("Invalid checkpoint spring degree");
                if (!archive.loading() && degrees[i])
                    std::memmove(values.data() + used, values.data() + i * degree, degrees[i] * sizeof(T));
                used += degrees[i];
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
                    used -= degrees[i];
                    auto* row = values.data() + i * degree;
                    std::memmove(row, values.data() + used, degrees[i] * sizeof(T));
                    std::fill(row + degrees[i], row + degree, unused);
                }
                upload(chunk, values.data(), bytes);
            }
        }
    }

  public:
    template<class Stream, class Archive, class Download, class Upload>
    void checkpoint(Stream& stream, Archive& archive, std::size_t rows, Download download, Upload upload) const
    {
        stream.column(counts, rows);
        spring_column(archive, rows, targets, gpu_no_contact, [=](cell_slot slot) { return slot < rows; }, download, upload);
        if (masks)
        {
            archive.template expect<std::uint32_t>(0x53505231, "spring ownership format");
            constexpr auto owners = static_cast<unsigned char>(spring_owner::all);
            spring_column(archive, rows, masks, static_cast<unsigned char>(0),
                [](unsigned char mask) { return mask != 0 && !(mask & ~owners); }, download, upload);
        }
    }

    template<class Download> void capture(snapshot_type& snapshot, std::size_t rows, Download download) const
    {
        snapshot.targets.clear();
        snapshot.offsets.clear();
        if (!enabled()) return;
        std::vector<unsigned int> degrees(rows);
        std::vector<cell_slot> edges(rows * degree);
        if (rows)
        {
            download(degrees.data(), counts, rows * sizeof(*counts));
            download(edges.data(), targets, edges.size() * sizeof(*targets));
        }
        snapshot.offsets.reserve(rows + 1);
        snapshot.offsets.push_back(0);
        for (std::size_t slot = 0; slot < rows; ++slot)
        {
            const auto start = edges.begin() + slot * degree;
            if (degrees[slot] > degree || snapshot.targets.size() + degrees[slot] > std::numeric_limits<unsigned int>::max())
                throw std::length_error("Invalid spring count in resident snapshot");
            snapshot.targets.insert(snapshot.targets.end(), start, start + degrees[slot]);
            snapshot.offsets.push_back(snapshot.targets.size());
        }
    }
};
}
