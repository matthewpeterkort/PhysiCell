#pragma once

#include "simulation/population/phenotype/cycle/profile_transition.h"
#include "simulation/cell/types.h"
#include "gpu/device_buffer.h"
#include "simulation/precision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct volume_components
{
    real nuclear, fluid, nuclear_solid, cytoplasmic_solid;
};

static_assert(sizeof(volume_components) == 4 * sizeof(real));

// In a staged launch, first_host is the initial slot in the current batch.
template<class Component>
struct volume_rows
{
    Component* device{};
    Component* tail{};
    cell_slot first_host{};

    KOKKOS_FUNCTION Component& operator[](cell_slot slot) const
    {
        return slot < first_host ? device[slot] : tail[slot - first_host];
    }
};

using volume_column = volume_rows<volume_components>;
using volume_input = volume_rows<const volume_components>;

struct volume_pipeline
{
    static constexpr unsigned int batch_size = 262'144;
    ExecutionSpace owner;
    phase_event ready;
    std::array<phase_event, 3> completed;
    std::array<ExecutionSpace, 3> spaces;
    std::array<device_buffer<volume_components>, 3> buffers;

    explicit volume_pipeline(ExecutionSpace space) : owner(space),
        spaces(Kokkos::Experimental::partition_space(space, 1, 1, 1))
    {
        for (auto& buffer : buffers)
            buffer.reserve(batch_size, 0, owner);
    }
};

class host_volumes
{
    Kokkos::View<volume_components*, Kokkos::SharedHostPinnedSpace> storage;
    std::vector<std::unique_ptr<volume_pipeline>> pipelines;

public:
    ~host_volumes()
    {
        if (storage.data())
            ExecutionSpace{}.fence("release volume tail");
    }

    volume_components* allocate(cell_slot slots)
    {
        if (static_cast<std::size_t>(slots) > std::numeric_limits<std::size_t>::max() / sizeof(volume_components))
            throw std::length_error("Host volume storage exceeds size_t");
        storage = decltype(storage)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "volume tail"), slots);
        return storage.data();
    }

    volume_pipeline& local_pipeline(const ExecutionSpace& owner)
    {
        for (auto& pipeline : pipelines)
            if (pipeline->owner == owner)
                return *pipeline;
        return *pipelines.emplace_back(std::make_unique<volume_pipeline>(owner));
    }
};

struct volume_state
{
    real radius, total_volume;
};

struct volume_seed
{
    volume_components components;
    real nuclear_target, cytoplasmic_target, calcified, rupture_volume;
    unsigned int geometry_type, nuclei;

    KOKKOS_FUNCTION void resize(volume_state& state, real total)
    {
        if (!(total > 0)) return;
        const auto ratio = total / state.total_volume;
        components.nuclear *= ratio;
        components.fluid *= ratio;
        components.nuclear_solid *= ratio;
        components.cytoplasmic_solid *= ratio;
        state.total_volume = total;
        state.radius = pow(total / real(4.188790204786391), real(1) / real(3));
        nuclear_target *= ratio;
        cytoplasmic_target *= ratio;
        rupture_volume *= ratio;
    }
};

struct volume_storage
{
    host_volumes staging;
    device_buffer<resident_volume_profile> profiles;
    device_buffer<resident_target_transitions> transitions;
};

struct volume_requirements
{
    cell_slot host_slots;
    bool rupture, calcified, nuclear, cytoplasmic, geometry, nuclei;
};

class resident_volume
{
    friend struct volume_binding;
    volume_column components{};
    const resident_volume_profile* profiles{};
    const resident_target_transitions* transitions{};
    real *calcified{}, *rupture_volume{}, *nuclear_target{}, *cytoplasmic_target{};
    unsigned *geometry_type{}, *nuclei{};

    KOKKOS_FUNCTION void copy(cell_slot from, cell_slot to) const
    {
        components[to] = components[from];
        if (geometry_type) geometry_type[to] = geometry_type[from];
        if (calcified) calcified[to] = calcified[from];
        if (rupture_volume) rupture_volume[to] = rupture_volume[from];
        if (nuclear_target) nuclear_target[to] = nuclear_target[from];
        if (cytoplasmic_target) cytoplasmic_target[to] = cytoplasmic_target[from];
    }

  public:
    using seed_type = volume_seed;
    using packed_type = volume_state;
    using capture_type = volume_capture;
    resident_volume() = default;
    explicit resident_volume(volume_column rows) : components(rows) {}
    KOKKOS_FUNCTION const volume_components& operator()(cell_slot slot) const { return components[slot]; }
    KOKKOS_FUNCTION const resident_volume_profile& rates(unsigned i) const { return profiles[i]; }
    KOKKOS_FUNCTION const resident_target_transitions& targets(unsigned i) const { return transitions[i]; }
    KOKKOS_FUNCTION real nuclear(cell_slot i, real base) const { return nuclear_target ? nuclear_target[i] : base; }
    KOKKOS_FUNCTION real fraction(cell_slot i) const { return calcified ? calcified[i] : 0; }
    KOKKOS_FUNCTION real rupture(cell_slot i) const { return rupture_volume ? rupture_volume[i] : 0; }
    KOKKOS_FUNCTION unsigned geometry(cell_slot i, unsigned type) const { return geometry_type ? geometry_type[i] : type; }

    void bind_profiles(const resident_volume_profile* rates, const resident_target_transitions* targets)
    {
        profiles = rates;
        transitions = targets;
    }
    cell_slot split() const { return components.first_host; }
    volume_components* host_tail() const { return components.tail; }
    void stage(volume_components* batch, cell_slot first) { components = {nullptr, batch, first}; }
    volume_input layout() const { return {components.device, components.tail, split()}; }

    KOKKOS_FUNCTION void seed(cell_slot i, const volume_seed& s) const
    {
        components[i] = s.components;
        if (geometry_type) geometry_type[i] = s.geometry_type;
        if (nuclei) nuclei[i] = s.nuclei;
        if (calcified) calcified[i] = s.calcified;
        if (rupture_volume) rupture_volume[i] = s.rupture_volume;
        if (nuclear_target) nuclear_target[i] = s.nuclear_target;
        if (cytoplasmic_target) cytoplasmic_target[i] = s.cytoplasmic_target;
    }

    KOKKOS_FUNCTION void scale_targets(cell_slot i, real factor) const
    {
        if (nuclear_target) nuclear_target[i] *= factor;
        if (cytoplasmic_target) cytoplasmic_target[i] *= factor;
    }

    KOKKOS_FUNCTION void partition(cell_slot from, volume_state& parent) const
    {
        parent.total_volume *= real(0.5);
        auto& v = components[from];
        v.nuclear *= real(0.5);
        v.fluid *= real(0.5);
        v.nuclear_solid *= real(0.5);
        v.cytoplasmic_solid *= real(0.5);
        if (nuclear_target) nuclear_target[from] *= real(0.5);
        if (rupture_volume) rupture_volume[from] *= real(0.5);
        parent.radius = pow(parent.total_volume / real(4.188790204786391), real(0.333333333333333333333));
    }

    // The packed daughter has already received the partitioned total and radius.
    KOKKOS_FUNCTION void inherit(cell_slot from, cell_slot to) const
    {
        if (cytoplasmic_target) cytoplasmic_target[from] *= real(0.5);
        copy(from, to);
    }

    // Mitosis determines both nucleus counts after partitioning the genome.
    template<class Mitosis, class Profiles>
    KOKKOS_FUNCTION void finish_division(cell_slot from, cell_slot to, const Mitosis& mitosis,
                                         Profiles profiles, unsigned type) const
    {
        mitosis.update_nuclei(nuclei, from, to, profiles, type);
    }

    template<class Mitosis>
    KOKKOS_FUNCTION void retain(const Mitosis& mitosis, cell_slot i) const { mitosis.retained_nuclei(nuclei, i); }

    KOKKOS_FUNCTION void relocate(cell_slot from, cell_slot to) const
    {
        copy(from, to);
        if (nuclei) nuclei[to] = nuclei[from];
    }

    KOKKOS_FUNCTION void change_type(cell_slot i, real target) const
    {
        if (nuclear_target) nuclear_target[i] = target;
    }

    KOKKOS_FUNCTION void death(cell_slot i, real rupture) const
    {
        if (nuclear_target) nuclear_target[i] = 0;
        if (cytoplasmic_target) cytoplasmic_target[i] = 0;
        if (rupture_volume) rupture_volume[i] = rupture;
    }

    template<class Update>
    KOKKOS_FUNCTION void update(cell_slot i, volume_state& state, const Update& value) const
    {
        state = {value.radius, value.total};
        components[i] = {value.nuclear, value.fluid, value.nuclear_solid, value.cytoplasmic_solid};
        if (calcified) calcified[i] = value.calcified;
        if (cytoplasmic_target) cytoplasmic_target[i] = value.target_cytoplasmic;
    }

    KOKKOS_FUNCTION void absorb(cell_slot source, cell_slot target, bool fuse, real total, volume_state& absorber) const
    {
        auto& volume = components[source];
        const auto& other = components[target];
        if (fuse)
        {
            if (nuclei)
                nuclei[source] += nuclei[target];
            volume.nuclear += other.nuclear;
            volume.nuclear_solid += other.nuclear_solid;
            volume.cytoplasmic_solid += other.cytoplasmic_solid;
            nuclear_target[source] += nuclear_target[target];
            if (cytoplasmic_target)
                cytoplasmic_target[source] += cytoplasmic_target[target];
        }
        else
        {
            volume.cytoplasmic_solid += other.cytoplasmic_solid;
            volume.cytoplasmic_solid += other.nuclear_solid;
        }
        volume.fluid += other.fluid;
        absorber.total_volume = total;
        absorber.radius = pow(total / real(4.188790204786391), real(0.333333333333333333333));
    }
    KOKKOS_FUNCTION static void consume(volume_state& absorbed) { absorbed.total_volume = 0; }

    KOKKOS_FUNCTION volume_capture capture(cell_slot i, const volume_state& state, unsigned type,
                                          const gpu_phenotype_input& p) const
    {
        return {state.radius, rupture(i), cytoplasmic_target ? cytoplasmic_target[i] : p.target_nuclear * p.target_ratio,
                geometry(i, type), nuclei ? nuclei[i] : 1u};
    }

    KOKKOS_FUNCTION bool matches(cell_slot a, cell_slot b) const
    {
        const auto equal = [=](const real* column) {
            return !column || Kokkos::bit_cast<real_bits>(column[a]) == Kokkos::bit_cast<real_bits>(column[b]);
        };
        return equal(nuclear_target) && equal(calcified) && equal(cytoplasmic_target) &&
               (!geometry_type || geometry_type[a] == geometry_type[b]) && (!nuclei || nuclei[a] == nuclei[b]);
    }

    template<class Stream> void checkpoint_components(Stream& stream, cell_slot count) const
    {
        const auto prefix = std::min(split(), count);
        stream.column(components.device, prefix);
        stream.column(components.tail, count - prefix);
    }
    template<class Stream> void checkpoint_targets(Stream& stream, cell_slot count) const
    {
        stream.column(calcified, count);
        stream.column(rupture_volume, count);
        stream.column(nuclear_target, count);
        stream.column(cytoplasmic_target, count);
    }
    template<class Stream> void checkpoint_geometry(Stream& stream, cell_slot count) const
    {
        stream.column(geometry_type, count);
        stream.column(nuclei, count);
    }
};

struct volume_binding
{
    using view_type = resident_volume;
    using storage_type = volume_storage;
    using requirements_type = volume_requirements;

    template<class Columns, class Storage>
    static view_type bind(const requirements_type& r, Storage& storage, Columns& columns, cell_slot slots)
    {
        if (r.host_slots > slots) throw std::invalid_argument("Host volume slots exceed cell capacity");
        const auto split = slots - r.host_slots;
        view_type view({columns.template allocate<volume_components>(split), storage.staging.allocate(r.host_slots), split});
        if (r.rupture) view.rupture_volume = columns.template allocate<real>(slots);
        if (r.calcified) view.calcified = columns.template allocate<real>(slots);
        if (r.nuclear) view.nuclear_target = columns.template allocate<real>(slots);
        if (r.cytoplasmic) view.cytoplasmic_target = columns.template allocate<real>(slots);
        if (r.geometry) view.geometry_type = columns.template allocate<unsigned>(slots);
        if (r.nuclei) view.nuclei = columns.template allocate<unsigned>(slots);
        return view;
    }
};
} // namespace BioFVM
