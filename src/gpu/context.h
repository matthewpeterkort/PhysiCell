#pragma once

namespace BioFVM
{
// Probe the linked backend without starting Kokkos or creating a simulation.
void check_device();
void prepare_standalone_context();
void gpu_finish_pending_work();
void gpu_release_standalone_context();
}
