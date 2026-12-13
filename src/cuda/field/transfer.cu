#include "storage.cuh"
#include "thomas.h"

#include <algorithm>
#include <type_traits>
#include <vector>

namespace BioFVM
{
namespace
{
constexpr std::size_t transfer_chunk_elements = 1u << 20;

template<class T>
void upload_host_values(device_buffer<T>& destination, std::span<const double> source)
{
    static_assert(std::is_same_v<T, real>);
    if constexpr (std::is_same_v<T, double>)
    {
        destination.upload(source);
    }
    else
    {
        destination.reserve(source.size());
        std::vector<T> staging(std::min(source.size(), transfer_chunk_elements));
        for (std::size_t offset = 0; offset < source.size();)
        {
            const auto count = std::min(staging.size(), source.size() - offset);
            for (std::size_t i = 0; i < count; ++i)
                staging[i] = static_cast<T>(source[offset + i]);
            CUDA_CHECK(cudaMemcpy(destination.data() + offset, staging.data(), count * sizeof(T),
                                  cudaMemcpyHostToDevice));
            offset += count;
        }
    }
}

void download_host_values(const device_buffer<real>& source, std::span<double> destination)
{
    if (destination.empty())
        return;
    if constexpr (std::is_same_v<real, double>)
    {
        pinned_snapshot_transfer(destination.size_bytes()).download(
            destination.data(), source.data(), destination.size_bytes());
    }
    else
    {
        const auto count_per_chunk = std::min(destination.size(), transfer_chunk_elements);
        std::vector<real> staging(count_per_chunk);
        pinned_snapshot_transfer transfer(staging.size() * sizeof(real));
        for (std::size_t offset = 0; offset < destination.size();)
        {
            const auto count = std::min(staging.size(), destination.size() - offset);
            transfer.download(staging.data(), source.data() + offset, count * sizeof(real));
            for (std::size_t i = 0; i < count; ++i)
                destination[offset + i] = static_cast<double>(staging[i]);
            offset += count;
        }
    }
}
} // namespace

gpu_field::gpu_field(const gpu_solver_params& params, unsigned int count)
    : devices(count), p{params.nx, params.ny, params.nz, params.ns, params.nv}
{
    if (params.ns && static_cast<std::size_t>(params.nv) > std::numeric_limits<std::size_t>::max() / params.ns)
        throw std::length_error("CUDA field dimensions overflow size_t");
    const auto elements = static_cast<std::size_t>(params.nv) * params.ns;
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(real))
        throw std::length_error("CUDA field byte size overflows size_t");
    // Each sweep depends on the preceding one. For small planes, three
    // groups of peer launches and joins cost more than the parallel solve.
    constexpr std::size_t minimum_values_per_device = 1u << 20;
    if (devices.multiple() && elements / devices.size() >= minimum_values_per_device)
    {
        concentrations.distribute(devices);
        transport = device_scope::all;
    }
    concentrations.reserve(elements);
    const auto coefficients = make_thomas_coefficients(params);
    diffusion_scale.upload(coefficients.scale);
    denom_x.upload(coefficients.x.forward);
    cx.upload(coefficients.x.backward);
    denom_y.upload(coefficients.y.forward);
    cy.upload(coefficients.y.backward);
    denom_z.upload(coefficients.z.forward);
    cz.upload(coefficients.z.backward);
    diffusing.upload(params.diff_subs);
    non_diffusing.upload(params.nodiff_subs);
    upload_host_values(decay, params.nodiff_decay);
    nd = params.diff_subs.size();
    nn = params.nodiff_subs.size();
}

Device_Field make_device_field(const gpu_solver_params& params, unsigned int devices)
{
    return Device_Field(new gpu_field(params, devices));
}

void report_device_work(const gpu_field& field)
{
    field.devices.report();
}

void Gpu_Field_Deleter::operator()(gpu_field* g) const noexcept
{
    delete g;
}

static __global__ void fill_field_plane(real* plane, unsigned int voxels, real value)
{
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < voxels)
        plane[index] = value;
}

void fill_field(gpu_field& field, std::span<const double> values)
{
    if (values.size() != field.p.ns)
        throw std::invalid_argument("Initial field needs one value per substrate");
    constexpr unsigned int threads = 256;
    const auto voxels = field.p.nv;
    const auto blocks = static_cast<unsigned int>((static_cast<std::size_t>(voxels) + threads - 1) / threads);
    field.devices.dispatch(field.transport, blocks, [&](unsigned int first, unsigned int count) {
        const auto offset = first * threads;
        for (std::size_t s = 0; s < values.size(); ++s)
        {
            fill_field_plane<<<count, threads>>>(
                field.concentrations.data() + s * voxels + offset, voxels - offset,
                static_cast<real>(values[s]));
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

void upload_field(gpu_field& field, std::span<const double> concentrations)
{
    if (concentrations.size() != field.concentrations.capacity())
        throw std::invalid_argument("Initial concentrations do not match the CUDA field");
    upload_host_values(field.concentrations, concentrations);
    ++field.telemetry.uploads;
    field.telemetry.field_bytes += concentrations.size() * sizeof(real);
}

void download_snapshot_field(gpu_field& field, std::span<double> concentrations)
{
    if (concentrations.size() != field.concentrations.capacity())
        throw std::invalid_argument("Snapshot dimensions do not match the CUDA field");
    download_host_values(field.concentrations, concentrations);
    ++field.telemetry.downloads;
    field.telemetry.field_bytes += concentrations.size() * sizeof(real);
}

const gpu_telemetry& field_telemetry(const gpu_field& field) noexcept
{
    return field.telemetry;
}
} // namespace BioFVM
