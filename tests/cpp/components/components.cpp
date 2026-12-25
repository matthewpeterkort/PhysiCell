// Adapter for testing kernels on explicit input batches. This target is
// independent of the production engine and shares its numerical functions.
#ifdef PHYSICELL_KOKKOS
#include "gpu/execution.h"
#endif

#include "batches.h"
#include "batch_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "pair_batch.h"
#include "secretion_layout.h"

#if defined(PHYSICELL_KOKKOS)

#include "gpu/device_buffer.h"
#include "simulation/field/device/storage.h"
#include "batch_storage.h"
#include "simulation/population/output/capture/contact_graph_capture.h"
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
    enqueue_LOD(g);
    ExecutionSpace{}.fence();
}

bool uses_kokkos() { return true; }
const char* batch_backend() { return ExecutionSpace::name(); }

} // namespace BioFVM

#include "phenotype_batches.h"
#include "mechanics_batches.h"
#include "secretion_batches.h"
#else
#include "host_backend.h"
#endif

namespace BioFVM {
const batch_telemetry& gpu_batch_telemetry(const batch_field* field)
{
    return field->batches;
}
} // namespace BioFVM
