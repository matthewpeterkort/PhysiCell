#pragma once

#include "execution.h"
#if defined(KOKKOS_ENABLE_CUDA)
#include "gpu/cuda/sort.h"
#elif defined(KOKKOS_ENABLE_SYCL)
#include "gpu/sycl/sort.h"
#endif

namespace BioFVM
{
template<class Value, class Count, class Predicate>
void select_rows(const Value* input, Value* selected, Count* count, std::size_t rows, Predicate keep)
{
    if (!rows)
    {
        fill_bytes(count, 0, sizeof(Count));
        return;
    }
    Kokkos::parallel_scan("select_rows", RowRange(ExecutionSpace{}, 0, rows),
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
