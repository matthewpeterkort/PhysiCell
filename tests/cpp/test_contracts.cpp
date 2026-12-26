#include "io/snapshot/observations.h"
#include "simulation/intracellular/state/owners.h"
#include "simulation/population/phases.h"
#include "simulation/population/snapshot_records.h"
#include "population_rows.h"

namespace
{
using namespace BioFVM;
template <class... Families>
concept ValidPlan = requires { typename PhysiCell::observation_plan<Families...>; };
using Identity = PhysiCell::identity_observations;
static_assert(ValidPlan<Identity> && !ValidPlan<Identity, Identity>);
static_assert(!ValidPlan<> && !ValidPlan<int>);
template <class T>
concept WritableRow = requires(T& view) { view.at(0) = view.at(1); };
template <class T>
concept PublicRows = requires(T& view) { view.rows; };
template <class T>
concept PublicWrite = requires(T& view) { view.write(0); };
template <class T>
concept PublicEvents = requires(T& queue) { queue.events; };

template <class T>
concept WritableLesions = requires(T& view) { view.row(0)[0].count = 1; };
template <class T>
concept CanReserve = requires(T& queue) { queue.reserve({}, 1, false); };
static_assert(WritableLesions<resident_lesions> && !WritableLesions<const resident_lesions>);
static_assert(WritableRow<resident_mitosis> && !WritableRow<const resident_mitosis>);
static_assert(!PublicRows<resident_mitosis> && !PublicWrite<resident_mitosis>);
using Queue = lineage_event_storage<HostBuffer>;
static_assert(HostQueue<Queue> && !PublicEvents<Queue> && !CanReserve<Queue>);
static_assert(std::movable<Queue> && !std::copyable<Queue>);
static_assert(!std::copy_constructible<transported_population>);
static_assert(!std::constructible_from<transported_population, gpu_resident_cells&, real>);
static_assert(!unique_members<&chemistry_state::pools, &chemistry_state::pools>);
static_assert(!PersistentChemistryState<resident_reaction_tables>);
static_assert(!SnapshotTransport<resident_snapshot_volume, 4, false>);
struct DuplicateStorage : column_binding<resident_mitosis>
{
    using storage_type = HostBuffer<int>;
};
static_assert(ColumnBinding<column_binding<resident_mitosis>, PopulationRows, cell_slot>);
static_assert(!ColumnBinding<DuplicateStorage, PopulationRows, cell_slot>);
} // namespace
