#pragma once

#include "simulation/intracellular/state/chromatin.h"

#include <concepts>
#include <type_traits>
#include <utility>

namespace BioFVM
{
// Signature probes only. Host tests instantiate the methods with real storage and archives.
struct state_storage_probe;
struct state_stream_probe;

template<class T>
concept AllocatedChemistryState = requires(T& state, state_storage_probe& columns, cell_slot count,
                                          const typename T::parameters_type* parameters) {
    { state.allocate(columns, count, parameters, 0u) } -> std::same_as<void>;
};

template<class T>
concept PersistentChemistryState = requires(const T& state, cell_slot from, cell_slot to,
                                           const chemical_profile* profiles, state_stream_probe& stream) {
    { state.seed(from, *profiles) } -> std::same_as<void>;
    { state.relocate(from, to) } -> std::same_as<void>;
    { state.divide(from, to) } -> std::same_as<void>;
    { state.change_type(from, profiles, 0u, 1u) } -> std::same_as<void>;
    { state.checkpoint(stream, to) } -> std::same_as<void>;
    { state.check_format(stream) } -> std::same_as<void>;
};

template<class T>
concept ObservedChemistryState = requires(const T& state, state_storage_probe& values, cell_slot count) {
    { state.capture(values, count, static_cast<void(*)(void*, const void*, std::size_t)>(nullptr)) }
        -> std::same_as<void>;
};

template<class Group, auto... Members>
struct state_members
{
    template<auto Member>
    using owner = std::remove_cvref_t<decltype(std::declval<Group&>().*Member)>;

    static_assert(sizeof...(Members) > 0);
    static_assert((AllocatedChemistryState<owner<Members>> && ...));
    static_assert((PersistentChemistryState<owner<Members>> && ...));
    static_assert((ObservedChemistryState<owner<Members>> && ...));

    template<class Test> static void each(Test test)
    {
        (test.template operator()<owner<Members>>(), ...);
    }
};

// Keep the member pointers available to host tests without pulling in the GPU runtime.
struct chemistry_state
{
    resident_chromatin chromatin;
};
using chemistry_owners = state_members<chemistry_state, &chemistry_state::chromatin>;
static_assert(sizeof(chemistry_owners) > 0);
}
