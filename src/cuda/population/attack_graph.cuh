#pragma once

#include "../population.h"

namespace BioFVM
{
struct attack_links
{
    cell_slot first_attacker = gpu_no_contact;
    cell_slot previous = gpu_no_contact;
    cell_slot next = gpu_no_contact;
};

#if defined(__CUDACC__)
#define PC_ATTACK_GRAPH_FN __host__ __device__
#else
#define PC_ATTACK_GRAPH_FN
#endif

// Each attacker owns one outgoing edge. A target's list indexes its incoming edges.
struct resident_attack_graph
{
    resident_attack_state* records;
    attack_links* links;

    PC_ATTACK_GRAPH_FN explicit operator bool() const { return records != nullptr; }
    PC_ATTACK_GRAPH_FN resident_attack_state& operator[](cell_slot slot) const { return records[slot]; }

    PC_ATTACK_GRAPH_FN void seed(cell_slot slot) const
    {
        records[slot] = {0, 0, gpu_no_contact};
        links[slot] = {};
    }

    PC_ATTACK_GRAPH_FN void start(cell_slot source, cell_slot target) const
    {
        records[source].target = target;
        auto& head = links[target].first_attacker;
        link_before(source, head);
        head = source;
    }

    PC_ATTACK_GRAPH_FN void link_before(cell_slot source, cell_slot old_head) const
    {
        links[source].next = old_head;
        if (old_head != gpu_no_contact)
            links[old_head].previous = source;
    }

    PC_ATTACK_GRAPH_FN cell_slot stop(cell_slot source) const
    {
        auto& target = records[source].target;
        const auto endpoint = target;
        if (endpoint == gpu_no_contact)
            return endpoint;

        auto& edge = links[source];
        if (edge.previous == gpu_no_contact)
            links[endpoint].first_attacker = edge.next;
        else
            links[edge.previous].next = edge.next;
        if (edge.next != gpu_no_contact)
            links[edge.next].previous = edge.previous;
        edge.previous = edge.next = gpu_no_contact;
        target = gpu_no_contact;
        return endpoint;
    }

    PC_ATTACK_GRAPH_FN void disconnect(cell_slot slot) const
    {
        stop(slot);
        while (links[slot].first_attacker != gpu_no_contact)
            stop(links[slot].first_attacker);
    }

    PC_ATTACK_GRAPH_FN void relocate(cell_slot from, cell_slot to) const
    {
        records[to] = records[from];
        links[to] = links[from];
        const auto& edge = links[to];
        const auto target = records[to].target;
        if (target != gpu_no_contact)
        {
            if (edge.previous == gpu_no_contact)
                links[target].first_attacker = to;
            else
                links[edge.previous].next = to;
            if (edge.next != gpu_no_contact)
                links[edge.next].previous = to;
        }
        for (auto source = edge.first_attacker; source != gpu_no_contact; source = links[source].next)
            records[source].target = to;
    }
};

#undef PC_ATTACK_GRAPH_FN
} // namespace BioFVM
