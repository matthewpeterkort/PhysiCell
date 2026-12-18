#pragma once

#include "execution.h"
#if defined(KOKKOS_ENABLE_CUDA)
#include "gpu/cuda/sort.h"
#elif defined(KOKKOS_ENABLE_SYCL)
#include "gpu/sycl/sort.h"
#endif

namespace BioFVM
{
template<class Value, class Functor>
void scan_rows(const char* label, std::size_t rows, Functor scan)
{
    const ExecutionSpace space;
#if defined(KOKKOS_ENABLE_SYCL)
    // oneAPI 2026.3 OpenCL CPU scans can corrupt prefixes across work groups.
    if (space.sycl_queue().get_device().is_cpu())
    {
        Kokkos::parallel_for(label, RowRange(space, 0, 1), KOKKOS_LAMBDA(std::size_t) {
            Value update{};
            if constexpr (requires { scan.init(update); })
                scan.init(update);
            for (std::size_t i = 0; i < rows; ++i)
                scan(i, update, true);
        });
        return;
    }
#endif
    Kokkos::parallel_scan(label, RowRange(space, 0, rows), scan);
}

template<class Value, class Count, class Predicate>
void select_rows(const Value* input, Value* selected, Count* count, std::size_t rows, Predicate keep)
{
    if (!rows)
    {
        fill_bytes(count, 0, sizeof(Count));
        return;
    }
    scan_rows<Count>("select_rows", rows,
        KOKKOS_LAMBDA(std::size_t i, Count& offset, bool final) {
            const auto row = input ? input[i] : static_cast<Value>(i);
            if (keep(row))
            {
                if (final)
                    selected[offset] = row;
                ++offset;
            }
            if (final && i == rows - 1)
                *count = offset;
        });
}
} // namespace BioFVM
