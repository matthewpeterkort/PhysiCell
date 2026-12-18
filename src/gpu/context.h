#pragma once

namespace BioFVM
{
// Probe the linked backend without starting Kokkos or creating a simulation.
void check_device();
void gpu_finish_pending_work();
}
