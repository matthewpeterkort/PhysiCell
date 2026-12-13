// Adapter for testing kernels on explicit input batches. This target is
// independent of the production engine and shares its numerical functions.
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <thrust/device_ptr.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#endif

#include "batches.h"
#include "batch_math.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "pair_batch.cuh"
#include "secretion_layout.cuh"

#if defined(__CUDACC__)

#include "cuda/device_buffer.cuh"
#include "cuda/field/storage.cuh"
#include "batch_storage.cuh"
#include "cuda/population/contact_graph_capture.cuh"
namespace BioFVM {
batch_field* batch_field_alloc(const gpu_solver_params& params)
{
    return new batch_field(params);
}

void batch_field_free(batch_field* field) { delete field; }

void batch_fill_field(batch_field* field, const std::vector<double>& values)
{
    fill_field(*field, std::vector<real>(values.begin(), values.end()));
}

void batch_upload(batch_field* field, const double* host)
{
    upload_field(*field, std::vector<real>(host, host + field->concentrations.capacity()));
}

void batch_download(batch_field* field, double* host)
{
    std::vector<real> values(field->concentrations.capacity());
    download_snapshot_field(*field, values);
    std::copy(values.begin(), values.end(), host);
}

const gpu_telemetry& batch_field_telemetry(const batch_field* field)
{
    return field_telemetry(*field);
}

void batch_solve_3D_LOD(batch_field* g)
{
    enqueue_3D_LOD(g);
    CUDA_CHECK(cudaDeviceSynchronize());
}

bool gpu_backend_is_cuda() { return true; }

} // namespace BioFVM

#include "phenotype_batches.cuh"
#include "mechanics_batches.cuh"
#include "secretion_batches.cuh"
#else
#include "host_backend.cuh"
#endif

namespace BioFVM {
const batch_telemetry& gpu_batch_telemetry(const batch_field* field)
{
    return field->batches;
}
} // namespace BioFVM
