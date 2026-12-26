#pragma once

#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace BioFVM
{
struct population_queue {};
struct population_workspace {};

template<class T>
concept HostQueue = std::same_as<typename T::host_lifetime, population_queue> &&
    requires(T& queue) { &T::reserve; queue.drain(); };

template<class T>
concept HostWorkspace = std::same_as<typename T::host_lifetime, population_workspace> &&
    requires(T& workspace) { &T::reserve; workspace.reset(); };

template<class T>
concept DeviceRecord = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>;

// A capture is a value containing borrowed pointers. Representation checks
// cannot establish pointer provenance, so only the binder supplies addresses.
template<class T>
concept BorrowedDeviceView = DeviceRecord<T> && requires(const T& view) {
    { view.enabled() } -> std::same_as<bool>;
};

template<class B, class Columns, class Slot>
concept HistoryBinding = requires(const typename B::requirements_type& requirements,
                                  typename B::storage_type& storage, Columns& columns, Slot slots) {
    typename B::storage_type::snapshot_type;
    { B::bind(requirements, storage, columns, slots) } -> std::same_as<void>;
    { storage.enabled() } -> std::same_as<bool>;
    { storage.rows() } -> std::same_as<Slot>;
    { storage.begin(slots) } -> DeviceRecord;
};

template<class Graph, class Slot>
concept ReconstructibleIndex = requires(const Graph& graph, Slot row, Slot count,
                                       Slot (*exchange)(Slot*, Slot)) {
    { graph.reconstruct(row, count, exchange) } -> std::same_as<bool>;
};

template<class B, class Slot>
concept RelationshipBinding = BorrowedDeviceView<typename B::view_type> &&
    requires(const typename B::requirements_type& requirements, typename B::storage_type& storage,
             const typename B::view_type& graph, Slot from, Slot to) {
        { B::bind(requirements, storage, from) } -> std::same_as<typename B::view_type>;
        typename B::view_type::snapshot_type;
        { graph.seed(from) } -> std::same_as<void>;
        { graph.disconnect(to) } -> std::same_as<void>;
        { graph.relocate(from, to) } -> std::same_as<void>;
        { B::view_type::rebuild_index } -> std::convertible_to<bool>;
        requires (!B::view_type::rebuild_index || ReconstructibleIndex<typename B::view_type, Slot>);
    };

template<class B>
concept ParameterBinding = BorrowedDeviceView<typename B::view_type> &&
    requires(const typename B::program_type& program, typename B::storage_type& storage) {
        { program.enabled() } -> std::same_as<bool>;
        { B::bind(program, storage) } -> std::same_as<typename B::view_type>;
    };

template<class B, class Columns, class Slot>
concept PersistentBinding = BorrowedDeviceView<typename B::view_type> &&
    requires(const typename B::program_type& program, typename B::storage_type& storage,
             Columns& columns, Slot slots) {
        { program.enabled() } -> std::same_as<bool>;
        { B::bind(program, storage, columns, slots) } -> std::same_as<typename B::view_type>;
    };

// Mandatory rows can span multiple address spaces. The split is a slot
// boundary, independent of any optional columns in the same owner.
template<class B, class Columns, class Slot>
concept PlacementBinding = DeviceRecord<typename B::view_type> &&
    requires(const typename B::requirements_type& requirements, typename B::storage_type& storage,
             Columns& columns, Slot slots, const typename B::view_type& view) {
        { requirements.host_slots } -> std::convertible_to<Slot>;
        { B::bind(requirements, storage, columns, slots) } -> std::same_as<typename B::view_type>;
        { view.split() } -> std::same_as<Slot>;
    };

template<class B, class Columns, class Slot>
concept ColumnBinding = BorrowedDeviceView<typename B::view_type> &&
    (!requires { typename B::storage_type; }) && (!requires { typename B::program_type; }) &&
    requires(const typename B::requirements_type& requirements, Columns& columns, Slot slots) {
        { B::bind(requirements, columns, slots) } -> std::same_as<typename B::view_type>;
        static_cast<typename B::view_type (*)(const typename B::requirements_type&, Columns&, Slot)>(&B::bind);
    };

struct table_range
{
    unsigned int first, count;
};

[[nodiscard]] inline table_range checked_range(std::size_t first, std::size_t count)
{
    constexpr auto limit = std::numeric_limits<unsigned int>::max();
    if (first > limit || count > limit - first)
        throw std::length_error("Packed table exceeds unsigned index range");
    return {static_cast<unsigned int>(first), static_cast<unsigned int>(count)};
}

// Reject partial programs before changing any existing device allocation.
template<DeviceRecord... T>
[[nodiscard]] bool tables_enabled(const std::vector<T>&... tables)
{
    if ((tables.empty() && ...))
        return false;
    if ((tables.empty() || ...))
        throw std::logic_error("Missing required parameter table");
    return true;
}

template<DeviceRecord T, class Buffer>
[[nodiscard]] const T* upload_table(Buffer& buffer, const std::vector<T>& rows)
{
    const T* data = buffer.upload(std::span<const T>(rows));
    if (!data)
        throw std::logic_error("Parameter upload returned an empty device pointer");
    return data;
}
} // namespace BioFVM
