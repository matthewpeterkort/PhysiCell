#pragma once

#include "simulation/intracellular/state/chromatin.h"

#include "simulation/intracellular/state/protein_synthesis.h"

#include <concepts>
#include <type_traits>
#include <utility>

namespace BioFVM
{
// Signature probes only. Host tests instantiate the methods with real storage and archives.
struct state_stream_probe;

template<class T>
concept Seedable = requires(const T& state, cell_slot slot) {
    { state.seed(slot) } -> std::same_as<void>;
} || requires(const T& state, cell_slot slot, const chemical_profile& profile) {
    { state.seed(slot, profile) } -> std::same_as<void>;
};

template<class T>
concept Divisible = requires(const T& state, cell_slot from, cell_slot to) {
    { state.divide(from, to) } -> std::same_as<void>;
};

template<class T>
concept Relocatable = requires(const T& state, cell_slot from, cell_slot to) {
    { state.relocate(from, to) } -> std::same_as<void>;
};

template<class T>
concept ChangesType = requires(const T& state, cell_slot slot, const chemical_profile* profiles) {
    { state.change_type(slot, profiles, 0u, 1u) } -> std::same_as<void>;
};

template<class T>
concept RetainsGenome = requires(const T& state, cell_slot slot) {
    { state.retain_genome(slot) } -> std::same_as<void>;
};

template<class T>
concept Restartable = requires(const T& state, cell_slot count, state_stream_probe& stream) {
    { state.checkpoint(stream, count) } -> std::same_as<void>;
    { state.check_format(stream) } -> std::same_as<void>;
};

template<class T>
concept ObservedChemistryState = requires(const T& state, typename T::snapshot_type& values, cell_slot count) {
    { state.capture(values, count, static_cast<void(*)(void*, const void*, std::size_t)>(nullptr)) }
        -> std::same_as<void>;
};

template<class T>
concept PersistentChemistryState = Seedable<T> && Divisible<T> && Relocatable<T> &&
    Restartable<T> && ObservedChemistryState<T> &&
    (T::changes_type == ChangesType<T>) && (T::retains_genome == RetainsGenome<T>);

template<class Group, auto... Members>
struct state_members
{
    template<auto Member>
    using owner = std::remove_cvref_t<decltype(std::declval<Group&>().*Member)>;

    static_assert(sizeof...(Members) > 0);
    static_assert((PersistentChemistryState<owner<Members>> && ...));

    template<class Test> static void each(Test test)
    {
        (test.template operator()<owner<Members>>(), ...);
    }
};

// Keep the member pointers available to host tests without pulling in the GPU runtime.
struct chemistry_state
{
    resident_chromatin chromatin;
    resident_protein_synthesis protein_synthesis;
};
using chemistry_owners = state_members<chemistry_state, &chemistry_state::chromatin,
                                      &chemistry_state::protein_synthesis>;
static_assert(sizeof(chemistry_owners) > 0);
}
