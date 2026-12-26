#pragma once

#include "simulation/intracellular/state/pools.h"
#include "simulation/intracellular/state/fluxes.h"
#include "simulation/intracellular/state/lesions.h"
#include "simulation/intracellular/state/production_variation.h"
#include "simulation/intracellular/state/replication.h"
#include "simulation/intracellular/state/mitosis.h"
#include "simulation/intracellular/state/dna_damage.h"
#include "simulation/intracellular/state/checkpoints.h"
#include "simulation/intracellular/state/apoptosis.h"
#include "simulation/intracellular/state/membrane_contacts.h"
#include "simulation/intracellular/state/removals.h"
#include "simulation/intracellular/state/chromatin.h"
#include "simulation/intracellular/state/protein_synthesis.h"
#include "simulation/intracellular/state/replication_forks.h"
#include "simulation/intracellular/state/fork_recovery.h"

#include "simulation/contracts/registry.h"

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
} || requires(const T& state, cell_slot slot, const typename T::seed_input& input) {
    { state.seed(slot, input) } -> std::same_as<void>;
};

template<class T>
concept Divisible = requires(const T& state, cell_slot from, cell_slot to) {
    { state.divide(from, to) } -> std::same_as<void>;
} || requires(const T& state, cell_slot from, cell_slot to, const typename T::division_input& input) {
    requires std::same_as<decltype(state.divide(from, to, input)), void> ||
             std::same_as<decltype(state.divide(from, to, input)), genome_partition>;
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
} || requires(const T& state, cell_slot slot, const typename T::retention_input& input) {
    { state.retain_genome(slot, input) } -> std::same_as<void>;
};

template<class T>
concept TaggedChemistryState = requires(const T& state, state_stream_probe& stream) {
    { state.check_format(stream) } -> std::same_as<void>;
};

template<class T>
concept Restartable = requires(const T& state, cell_slot count, state_stream_probe& stream) {
    { state.checkpoint(stream, count) } -> std::same_as<void>;
    requires TaggedChemistryState<T> || (!T::tagged_format);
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

// Tables and well-wide accumulators outlive individual cell slots.
template<class T>
concept PopulationChemistry = std::same_as<T, resident_reaction_tables> ||
    (std::same_as<T, resident_removal_ledger> &&
     requires(const T& state, typename T::snapshot_type& snapshot, state_stream_probe& stream) {
         { state.checkpoint(stream) } -> std::same_as<void>;
         { state.capture(snapshot, static_cast<void(*)(void*, const void*, std::size_t)>(nullptr)) }
             -> std::same_as<void>;
     });

template<auto Member> struct registered_member {};

template<auto... Members>
inline constexpr bool unique_members = distinct_types<registered_member<Members>...>;

template<class Group, auto... Members>
struct state_members
{
    template<auto Member>
    using owner = std::remove_cvref_t<decltype(std::declval<Group&>().*Member)>;

    static_assert(sizeof...(Members) > 0 && unique_members<Members...>);
    static_assert((std::is_member_object_pointer_v<decltype(Members)> && ...));
    static_assert(((PersistentChemistryState<owner<Members>> || PopulationChemistry<owner<Members>>) && ...));

    template<class Test> static void each(Test test)
    {
        (test.template operator()<owner<Members>>(), ...);
    }
};

// Keep the member pointers available to host tests without pulling in the GPU runtime.
struct chemistry_state
{
    resident_reaction_tables reaction_tables;
    resident_removal_ledger removal_ledger;
    resident_pools pools;
    resident_fluxes fluxes;
    resident_lesions lesions;
    resident_production_variation production_variation;
    resident_replication replication;
    resident_replication_forks replication_forks;
    resident_fork_labels fork_labels;
    resident_fork_response fork_response;
    resident_fork_handoff fork_handoff;
    resident_dormant_origins dormant_origins;
    resident_fork_recovery fork_recovery;
    resident_mitosis mitosis;
    resident_dna_damage dna_damage;
    resident_checkpoints checkpoints;
    resident_apoptosis apoptosis;
    resident_membrane_contacts membrane_contacts;
    resident_chromatin chromatin;
    resident_protein_synthesis protein_synthesis;
};
using chemistry_owners = state_members<chemistry_state, &chemistry_state::chromatin,
                                      &chemistry_state::protein_synthesis,
                                      &chemistry_state::pools,
                                      &chemistry_state::fluxes,
                                      &chemistry_state::lesions,
                                      &chemistry_state::production_variation,
                                      &chemistry_state::replication,
                                      &chemistry_state::replication_forks,
                                      &chemistry_state::fork_labels,
                                      &chemistry_state::fork_response,
                                      &chemistry_state::fork_handoff,
                                      &chemistry_state::dormant_origins,
                                      &chemistry_state::fork_recovery,
                                      &chemistry_state::mitosis,
                                      &chemistry_state::dna_damage,
                                      &chemistry_state::checkpoints,
                                      &chemistry_state::apoptosis,
                                      &chemistry_state::membrane_contacts,
                                      &chemistry_state::reaction_tables,
                                      &chemistry_state::removal_ledger>;
static_assert(sizeof(chemistry_owners) > 0);
}
