// The CUDA runtime keeps the field and population on the device. Its 3D LOD
// solver applies scalar decay to non-diffusing substrates and uses three
// implicit Thomas sweeps for the remaining substrates. Host component tests
// compile this translation unit with the serial field backend instead.

#include "runtime.h"
#include "resident_cells.h"

#include <vector>
#include <cstddef>
#include <cstring>
#include <unordered_map>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <array>
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <limits>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>

// CUDA runtime must be included at global scope, before entering BioFVM.
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/reverse_iterator.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#endif

namespace BioFVM {
#include "detail/runtime_common.cuh"

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
#include "detail/runtime_cuda_backend.cuh"
#else
#include "detail/runtime_host_backend.cuh"
#endif

// The resident timestep shares internal device kernels with this translation unit.
#include "resident_cells.cuh"

// Telemetry belongs to each allocated field, so independent fields keep independent counts.
unsigned long long gpu_gradient_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.gradient_bytes : 0; }
unsigned long long gpu_gradient_snapshot_download_count(const gpu_field* g) { return g ? g->telemetry.gradient_snapshot_downloads : 0; }
unsigned long long gpu_motility_update_count(const gpu_field* g) { return g ? g->telemetry.motility_updates : 0; }
unsigned long long gpu_motility_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.motility_bytes : 0; }
unsigned long long gpu_motion_update_count(const gpu_field* g) { return g ? g->telemetry.motion_updates : 0; }
unsigned long long gpu_motion_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.motion_bytes : 0; }
unsigned long long gpu_shared_motion_update_count(const gpu_field* g) { return g ? g->telemetry.shared_motion_updates : 0; }
unsigned long long gpu_shared_motion_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.shared_motion_bytes : 0; }
unsigned long long gpu_pair_force_count(const gpu_field* g) { return g ? g->telemetry.pair_forces : 0; }
unsigned long long gpu_pair_force_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.pair_bytes : 0; }
unsigned long long gpu_interaction_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.interaction_bytes : 0; }
unsigned long long gpu_spring_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.spring_bytes : 0; }
unsigned long long gpu_phenotype_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.phenotype_bytes : 0; }
unsigned long long gpu_lifecycle_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.lifecycle_bytes : 0; }
unsigned long long gpu_rule_evaluation_count(const gpu_field* g) { return g ? g->telemetry.rule_evaluations : 0; }
unsigned long long gpu_rule_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.rule_bytes : 0; }
unsigned long long gpu_field_upload_count(const gpu_field* g) { return g ? g->telemetry.uploads : 0; }
unsigned long long gpu_field_download_count(const gpu_field* g) { return g ? g->telemetry.downloads : 0; }
unsigned long long gpu_field_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.field_bytes : 0; }
unsigned long long gpu_secretion_transfer_bytes(const gpu_field* g) { return g ? g->telemetry.secretion_bytes : 0; }
unsigned long long gpu_secretion_layout_rebuild_count(const gpu_field* g) { return g ? g->telemetry.secretion_rebuilds : 0; }
unsigned long long gpu_secretion_layout_patch_count(const gpu_field* g) { return g ? g->telemetry.secretion_patches : 0; }
unsigned long long gpu_secretion_motion_rebuild_count(const gpu_field* g) { return g ? g->telemetry.secretion_motion_rebuilds : 0; }
const gpu_telemetry& gpu_field_telemetry(const gpu_field* g)
{
    static const gpu_telemetry empty;
    return g ? g->telemetry : empty;
}

void gpu_reset_transfer_counters(gpu_field* g)
{
    if (g)
        g->telemetry.reset();
}

}; // namespace BioFVM
