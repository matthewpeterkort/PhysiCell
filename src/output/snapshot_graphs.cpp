/*
###############################################################################
# If you use PhysiCell in your project, please cite PhysiCell and the version #
# number, such as below:                                                      #
#                                                                             #
# We implemented and solved the model using PhysiCell (Version x.y.z) [1].    #
#                                                                             #
# [1] A Ghaffarizadeh, R Heiland, SH Friedman, SM Mumenthaler, and P Macklin, #
#     PhysiCell: an Open Source Physics-Based Cell Simulator for Multicellu-  #
#     lar Systems, PLoS Comput. Biol. 14(2): e1005991, 2018                   #
#     DOI: 10.1371/journal.pcbi.1005991                                       #
#                                                                             #
# See VERSION.txt or call get_PhysiCell_version() to get the current version  #
#     x.y.z. Call display_citations() to get detailed information on all cite-#
#     able software used in your PhysiCell application.                       #
#                                                                             #
# Because PhysiCell extensively uses BioFVM, we suggest you also cite BioFVM  #
#     as below:                                                               #
#                                                                             #
# We implemented and solved the model using PhysiCell (Version x.y.z) [1],    #
# with BioFVM [2] to solve the transport equations.                           #
#                                                                             #
# [1] A Ghaffarizadeh, R Heiland, SH Friedman, SM Mumenthaler, and P Macklin, #
#     PhysiCell: an Open Source Physics-Based Cell Simulator for Multicellu-  #
#     lar Systems, PLoS Comput. Biol. 14(2): e1005991, 2018                   #
#     DOI: 10.1371/journal.pcbi.1005991                                       #
#                                                                             #
# [2] A Ghaffarizadeh, SH Friedman, and P Macklin, BioFVM: an efficient para- #
#     llelized diffusive transport solver for 3-D biological simulations,     #
#     Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730  #
#                                                                             #
###############################################################################
#                                                                             #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)     #
#                                                                             #
# Copyright (c) 2015-2025, Paul Macklin and the PhysiCell Project             #
# All rights reserved.                                                        #
#                                                                             #
# Redistribution and use in source and binary forms, with or without          #
# modification, are permitted provided that the following conditions are met: #
#                                                                             #
# 1. Redistributions of source code must retain the above copyright notice,   #
# this list of conditions and the following disclaimer.                       #
#                                                                             #
# 2. Redistributions in binary form must reproduce the above copyright        #
# notice, this list of conditions and the following disclaimer in the         #
# documentation and/or other materials provided with the distribution.        #
#                                                                             #
# 3. Neither the name of the copyright holder nor the names of its            #
# contributors may be used to endorse or promote products derived from this   #
# software without specific prior written permission.                         #
#                                                                             #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" #
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE   #
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE  #
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE   #
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR         #
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF        #
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS    #
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN     #
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)     #
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE  #
# POSSIBILITY OF SUCH DAMAGE.                                                 #
#                                                                             #
###############################################################################
*/

#include "snapshot.h"
#include "binary_file.h"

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
class Snapshot_Contact_Rows
{
    static constexpr auto absent = gpu_no_contact - 1;
    std::vector<unsigned int> dense;
    std::unordered_map<unsigned int, unsigned int> sparse;

    unsigned int lookup(unsigned int id) const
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
        unsigned int last_id = 0;
        for (std::size_t i = 0; i < cells; ++i)
            last_id = std::max(last_id, snapshot.id(i));
        const auto entries = static_cast<std::size_t>(last_id) + 1;
        if (entries <= 2 * cells)
        {
            dense.assign(entries, absent);
            for (std::size_t i = 0; i < cells; ++i)
                dense[snapshot.id(i)] = gpu_no_contact;
            for (unsigned int row = 0; row < snapshot.contact_ids.size(); ++row)
            {
                const auto id = snapshot.contact_ids[row];
                if (id < dense.size() && dense[id] != absent)
                    dense[id] = row;
            }
        }
        else
        {
            sparse.reserve(cells);
            for (std::size_t i = 0; i < cells; ++i)
                sparse.emplace(snapshot.id(i), gpu_no_contact);
            for (unsigned int row = 0; row < snapshot.contact_ids.size(); ++row)
            {
                const auto entry = sparse.find(snapshot.contact_ids[row]);
                if (entry != sparse.end())
                    entry->second = row;
            }
        }
    }

    bool contains(unsigned int id) const { return lookup(id) != absent; }
    unsigned int row(unsigned int id) const
    {
        const auto entry = lookup(id);
        return entry == absent ? gpu_no_contact : entry;
    }
};

bool contacts_aligned(const resident_snapshot& snapshot)
{
    if (snapshot.size() != snapshot.contact_ids.size())
        return false;
    for (std::size_t i = 0; i < snapshot.size(); ++i)
        if (snapshot.id(i) != snapshot.contact_ids[i])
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
    std::vector<unsigned int> current(snapshot.contact_ids.size(), gpu_no_contact);
    for (unsigned int slot = 0; slot < snapshot.size(); ++slot)
    {
        const auto row = lookup.row(snapshot.id(slot));
        if (row != gpu_no_contact)
            current[row] = slot;
    }
    const auto visit = [&](std::size_t slot, const auto& emit) {
        const auto row = lookup.row(snapshot.id(slot));
        if (row == gpu_no_contact)
            return;
        for (auto i = snapshot.contact_offsets[row]; i < snapshot.contact_offsets[row + 1]; ++i)
        {
            const auto target = current[snapshot.contacts[i]];
            if (target != gpu_no_contact)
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

constexpr auto id_digits = std::numeric_limits<unsigned int>::digits10 + 1;

// Each worker renders a contiguous set of rows. Limit both rows and edges so
// a dense contact graph does not require a second graph-sized host buffer.
void write_aligned_contacts(Binary_File& file, const resident_snapshot& snapshot)
{
    constexpr std::size_t batch_rows = 32768;
    constexpr std::size_t batch_edges = 262144;
    const auto& offsets = snapshot.contact_offsets;
    const auto render = [&](std::size_t first, std::size_t end) {
        const auto limit = (end - first) * (id_digits + 3) +
            static_cast<std::size_t>(offsets[end] - offsets[first]) * (id_digits + 1);
        std::vector<char> text(limit);
        auto* out = text.data();
        for (auto slot = first; slot < end; ++slot)
        {
            if (slot)
                *out++ = '\n';
            out = std::to_chars(out, out + id_digits, snapshot.contact_ids[slot]).ptr;
            *out++ = ':';
            *out++ = ' ';
            for (auto i = offsets[slot]; i < offsets[slot + 1]; ++i)
            {
                if (i != offsets[slot])
                    *out++ = ',';
                out = std::to_chars(out, out + id_digits, snapshot.contact_ids[snapshot.contacts[i]]).ptr;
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
    const auto append = [&](unsigned int id) {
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
            if (row == gpu_no_contact)
                continue;
            bool first = true;
            for (auto i = snapshot.contact_offsets[row]; i < snapshot.contact_offsets[row + 1]; ++i)
            {
                const auto neighbor = snapshot.contact_ids[snapshot.contacts[i]];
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
            const auto first = snapshot.spring_offsets[slot];
            for (auto i = first; i < snapshot.spring_offsets[slot + 1]; ++i)
            {
                if (i != first)
                    *out++ = ',';
                append(snapshot.id(snapshot.springs[i]));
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
    const bool has_neighbors = !snapshot.contacts.empty();
    const bool has_springs = !snapshot.springs.empty();
    if (format == Snapshot_Format::compact)
    {
        Snapshot_Graph_Files paths;
        if (has_neighbors)
        {
            paths.neighbors = base + "_neighbors.bin";
            if (contacts_aligned(snapshot))
                write_csr(paths.neighbors, snapshot.contact_offsets, snapshot.contacts);
            else
                write_remapped_contacts(paths.neighbors, snapshot);
        }
        if (has_springs)
        {
            paths.springs = base + "_springs.bin";
            write_csr(paths.springs, snapshot.spring_offsets, snapshot.springs);
        }
        return paths;
    }
    Snapshot_Graph_Files paths{base + "_cell_neighbor_graph.txt", base + "_attached_cells_graph.txt",
                               base + "_spring_attached_cells_graph.txt"};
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
