#include "gpu/execution.h"
#include "simulation/field/device/storage.h"
#include "simulation/field/device/diffusion/thomas.h"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace BioFVM
{
gpu_field::gpu_field(const gpu_solver_params& params, unsigned int count)
    : devices(count), p{params.nx, params.ny, params.nz, params.ns, params.nv}, dimension(params.dimension)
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
    decay.upload(std::vector<real>(params.nodiff_decay.begin(), params.nodiff_decay.end()));
    nd = params.diff_subs.size();
    nn = params.nodiff_subs.size();
    vessels.upload(params.vessels);
    fibers.upload(params.fibers);
    if (!params.fixed_faces.empty())
    {
        const std::array areas{p.ny * p.nz, p.nx * p.nz, p.nx * p.ny};
        std::vector<unsigned int> masks(p.ns);
        for (const auto& boundary : params.fixed_faces)
            masks.at(boundary.substrate) |= 1u << static_cast<unsigned int>(boundary.face);
        std::vector<Fixed_Face_Work> work;
        work.reserve(params.fixed_faces.size());
        for (const auto& boundary : params.fixed_faces)
        {
            const auto face = static_cast<unsigned int>(boundary.face);
            work.push_back({boundary, masks[boundary.substrate] & (~0u << (face + 1))});
            fixed_face_blocks = std::max(fixed_face_blocks, 1 + (areas[face / 2] - 1) / fixed_face_threads);
        }
        fixed_faces.upload(work);
        if (!params.boundary_schedule.empty())
        {
            scheduled_faces = std::move(work);
            boundary_schedule.assign(params.boundary_schedule.begin(), params.boundary_schedule.end());
        }
    }
    if (!params.medium_schedule.empty())
        medium_schedule.assign(params.medium_schedule.begin(), params.medium_schedule.end());
    liquid.initialize(params.fluid);
    column.initialize(params);
    circulation.initialize(params);
    mesh.initialize(params);
    chemistry.initialize(params);
    buffer = params.buffer;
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

static void fill_field_plane(const ExecutionSpace& space, std::size_t work_items, real* plane, unsigned int voxels,
                             real value)
{
    Kokkos::parallel_for("fill_field_plane", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto index = flat;
        if (index < voxels)
            plane[index] = value;
    });
}

void fill_field(gpu_field& field, std::span<const real> values)
{
    if (values.size() != field.p.ns)
        throw std::invalid_argument("Initial field needs one value per substrate");
    constexpr unsigned int threads = 256;
    const auto voxels = field.p.nv;
    const auto blocks = static_cast<unsigned int>((static_cast<std::size_t>(voxels) + threads - 1) / threads);
    field.devices.dispatch(field.transport, blocks, [&](const ExecutionSpace& space, unsigned int first, unsigned int count) {
        const auto offset = first * threads;
        for (std::size_t s = 0; s < values.size(); ++s)
        {
            fill_field_plane(space, static_cast<std::size_t>(count) * threads,
                field.concentrations.data() + s * voxels + offset, voxels - offset,
                values[s]);
        }
    });
}

void upload_field(gpu_field& field, std::span<const real> concentrations)
{
    if (concentrations.size() != field.concentrations.capacity())
        throw std::invalid_argument("Initial concentrations do not match the CUDA field");
    field.concentrations.upload(concentrations);
    ++field.telemetry.uploads;
    field.telemetry.field_bytes += concentrations.size() * sizeof(real);
}

void download_snapshot_field(gpu_field& field, std::span<real> concentrations)
{
    if (concentrations.size() != field.concentrations.capacity())
        throw std::invalid_argument("Snapshot dimensions do not match the CUDA field");
    if (!concentrations.empty())
        pinned_snapshot_transfer(concentrations.size_bytes()).download(
            concentrations.data(), field.concentrations.data(), concentrations.size_bytes());
    ++field.telemetry.downloads;
    field.telemetry.field_bytes += concentrations.size() * sizeof(real);
}

const gpu_telemetry& field_telemetry(const gpu_field& field) noexcept
{
    return field.telemetry;
}
} // namespace BioFVM
