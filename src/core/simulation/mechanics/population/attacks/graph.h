#pragma once

#include "gpu/host_device.h"

#include "simulation/mechanics/contact/records.h"

namespace BioFVM
{
struct attack_links
{
    cell_slot first_attacker = gpu_no_contact;
    cell_slot previous = gpu_no_contact;
    cell_slot next = gpu_no_contact;
};

// Each attacker owns one outgoing edge. A target's list indexes its incoming edges.
class resident_attack_graph
{
    resident_attack_state* records{};
    attack_links* links{};

  public:
    using snapshot_type = attack_snapshot;
    static constexpr bool rebuild_index = true;

    resident_attack_graph() = default;
    resident_attack_graph(resident_attack_state* rows, attack_links* index) : records(rows), links(index) {}

    PC_HOST_DEVICE bool enabled() const { return records != nullptr; }
    PC_HOST_DEVICE explicit operator bool() const { return enabled(); }
    PC_HOST_DEVICE cell_slot target(cell_slot slot) const { return records[slot].target; }
    PC_HOST_DEVICE real time(cell_slot slot) const { return records[slot].time; }
    PC_HOST_DEVICE real delivered(cell_slot slot) const { return records[slot].delivered; }
    PC_HOST_DEVICE void set_time(cell_slot slot, real value) const { records[slot].time = value; }
    PC_HOST_DEVICE void reset_delivery(cell_slot slot) const { records[slot].delivered = 0; }
    PC_HOST_DEVICE void deliver(cell_slot slot, real amount) const { records[slot].delivered += amount; }

    PC_HOST_DEVICE void divide(cell_slot parent, cell_slot daughter) const
    {
        if (!enabled()) return;
        set_time(parent, 0);
        seed(daughter);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        stream.column(records, count);
    }

    template<class Download> void capture(snapshot_type& snapshot, std::size_t count, Download download) const
    {
        snapshot.records.resize(enabled() ? count : 0);
        if (!snapshot.records.empty())
            download(snapshot.records.data(), records, count * sizeof(*records));
    }

    template<class Fill> void clear_index(cell_slot count, Fill fill) const
    {
        fill(links, 0xff, count * sizeof(*links));
    }

    template<class Exchange>
    PC_HOST_DEVICE bool reconstruct(cell_slot slot, cell_slot count, Exchange exchange) const
    {
        const auto endpoint = target(slot);
        if (endpoint == gpu_no_contact) return true;
        if (endpoint >= count || endpoint == slot) return false;
        link_before(slot, exchange(&links[endpoint].first_attacker, slot));
        return true;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        if (!enabled()) return;
        records[slot] = {0, 0, gpu_no_contact};
        links[slot] = {};
    }

    PC_HOST_DEVICE void start(cell_slot source, cell_slot target) const
    {
        records[source].target = target;
        auto& head = links[target].first_attacker;
        link_before(source, head);
        head = source;
    }

  private:
    PC_HOST_DEVICE void link_before(cell_slot source, cell_slot old_head) const
    {
        links[source].next = old_head;
        if (old_head != gpu_no_contact)
            links[old_head].previous = source;
    }

  public:
    PC_HOST_DEVICE cell_slot stop(cell_slot source) const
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

    PC_HOST_DEVICE void disconnect(cell_slot slot) const
    {
        if (!enabled()) return;
        stop(slot);
        while (links[slot].first_attacker != gpu_no_contact)
            stop(links[slot].first_attacker);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (!enabled()) return;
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

} // namespace BioFVM
