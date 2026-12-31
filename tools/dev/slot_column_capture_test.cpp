// Regression test for the [[no_unique_address]] capture bug.
//
// With an empty [[no_unique_address]] metadata member in slot_column,
// this nvcc 13 / Kokkos 5.3.1 build zeroes a containing struct when it
// is passed by value (kernel capture and scalar deep_copy). That made
// every resident_view-capturing kernel see null columns, so seeding
// wrote nothing visible and periodic snapshots crashed.
//
// Build (from the repository root, after a CUDA Kokkos install):
//   nvcc -O3 -std=c++20 --extended-lambda --expt-relaxed-constexpr \
//     -Xcompiler=-pthread -arch=sm_86 -DPHYSICELL_KOKKOS \
//     -DPHYSICELL_EXPECT_cuda \
//     -isystem build/kokkos-cuda-AMPERE86/install/include \
//     -DPHYSICELL_FP32=1 -Isrc/core -x cu \
//     tools/dev/slot_column_capture_test.cpp -o /tmp/slot_column_capture_test \
//     -L build/kokkos-cuda-AMPERE86/install/lib \
//     -lkokkoscore -lkokkoscontainers -lkokkossimd -ldl -lcuda
//   /tmp/slot_column_capture_test
//
// Exits non-zero if the captured pointers do not survive.
#include "simulation/population/state.h"
#include <Kokkos_Core.hpp>
#include <cstdio>

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    BioFVM::resident_cell_state* ptr = new BioFVM::resident_cell_state[4];
    BioFVM::resident_view view;
    view.cells = BioFVM::resident_cell_rows(ptr);
    view.runtime.seed = 12345;

    bool cells_ok = false, seed_ok = false;
    {
    Kokkos::View<unsigned long long*> out("out", 2);
    Kokkos::parallel_for("slot_column_capture", Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>(Kokkos::Cuda{}, 0, 1),
        KOKKOS_LAMBDA(std::size_t) {
            out(0) = reinterpret_cast<unsigned long long>(view.cells.data());
            out(1) = view.runtime.seed;
        });
    unsigned long long captured_cells = 0, captured_seed = 0;
    {
        auto host_out = Kokkos::create_mirror_view(out);
        Kokkos::deep_copy(host_out, out);
        captured_cells = host_out(0);
        captured_seed = host_out(1);
    } // destroy the mirror before finalize
    cells_ok = captured_cells == reinterpret_cast<unsigned long long>(ptr);
    seed_ok = captured_seed == 12345;
    } // destroy all Views before finalize
    std::printf("captured cells=%s seed=%s\n", cells_ok ? "OK" : "BROKEN", seed_ok ? "OK" : "BROKEN");
    Kokkos::finalize();
    return (cells_ok && seed_ok) ? 0 : 1;
}
