// Private CUDA implementation detail. Included in the runtime translation unit.
static __global__ void evaluate_pair_forces(pair_view view, gpu_pair_result* results, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        visit_pairs<false>(view, i, results[i], nullptr);
}

template<bool implicit_bins = false, class Cell, class Position, class Reach>
static __global__ void write_pair_contacts(pair_geometry<Cell, Position, Reach> view, std::size_t count,
                                           const unsigned int* offsets, unsigned int* contacts)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto row = std::is_same_v<Position, spatial_xyz> ? view.voxel_cells[i] : i;
    if (offsets[row] != offsets[row + 1])
    {
        gpu_pair_result result{};
        visit_pairs<true, implicit_bins>(view, i, result, contacts + offsets[row]);
    }
}

struct pair_contact_count
{
    __host__ __device__ unsigned int operator()(const gpu_pair_result& row) const { return row.contacts; }
};

static const unsigned int* build_device_contact_offsets(gpu_field* g, std::size_t count)
{
    g->pair_contact_offsets.reserve(count + 1);
    auto* offsets = g->pair_contact_offsets.data;
    const auto counts = thrust::make_transform_iterator(g->pair_results.data, pair_contact_count{});
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, bytes, counts, offsets + 1, count));
    g->pair_contact_scan_scratch.reserve(bytes);
    CUDA_CHECK(cudaMemsetAsync(offsets, 0, sizeof(*offsets)));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(g->pair_contact_scan_scratch.data, bytes, counts, offsets + 1, count));
    return offsets;
}

static const gpu_cell_location* sync_cell_locations(gpu_field* g, const gpu_pair_batch& batch)
{
    const auto count = batch.positions.size();
    const bool can_reuse = g->pair_motion_owner == &batch && g->pair_motion_epoch == batch.motion_epoch &&
                           g->cell_locations.capacity >= count;
    g->pair_motion_owner = nullptr;
    if (can_reuse)
    {
        // Only rows actually applied by the host are guaranteed to match the
        // previous device prediction. Births, deaths, and interactions may edit them.
        const auto matches = [&](std::size_t row) {
            if (row >= batch.motion_outputs.size())
                return false;
            const auto& previous = batch.motion_outputs[row];
            const auto& current = batch.positions[row];
            return previous.mechanics_voxel == current.mechanics_voxel &&
                previous.diffusion_voxel == current.diffusion_voxel &&
                std::memcmp(previous.position, current.position, sizeof(current.position)) == 0;
        };
        std::array<std::pair<std::size_t, std::size_t>, 16> ranges{};
        std::size_t range_count = 0;
        std::size_t slot = 0;
        while (slot < count)
        {
            if (matches(slot))
            {
                ++slot;
                continue;
            }
            if (range_count == ranges.size())
                break;
            const auto first = slot++;
            while (slot < count && !matches(slot))
                ++slot;
            ranges[range_count++] = {first, slot};
        }
        if (slot == count)
        {
            for (std::size_t i = 0; i < range_count; ++i)
            {
                const auto first = ranges[i].first;
                const auto bytes = (ranges[i].second - first) * sizeof(gpu_cell_location);
                CUDA_CHECK(cudaMemcpy(g->cell_locations.data + first, batch.positions.data() + first,
                                      bytes, cudaMemcpyHostToDevice));
                g->telemetry.pair_bytes += bytes;
            }
            return g->cell_locations.data;
        }
    }
    g->telemetry.pair_bytes += count * sizeof(gpu_cell_location);
    return g->cell_locations.upload(batch.positions);
}

void gpu_compute_pair_forces(gpu_field* g, gpu_pair_batch& batch)
{
    batch.velocity_includes_motility = false;
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
    {
        g->pair_motion_owner = nullptr;
        prepare_contact_offsets(batch);
        return;
    }
    if (g->pair_topology != batch.topology)
    {
        g->pair_neighbor_offsets.upload(batch.topology->offsets);
        g->pair_neighbors.upload(batch.topology->voxels);
        g->pair_centers.upload(batch.topology->centers);
        g->telemetry.pair_bytes += (batch.topology->offsets.size() + batch.topology->voxels.size()) * sizeof(unsigned int) +
                        batch.topology->centers.size() * sizeof(gpu_pair_voxel_center);
        g->pair_topology = batch.topology;
    }
    if (g->pair_membership != batch.membership)
    {
        g->pair_voxel_offsets.upload(batch.membership->offsets);
        g->pair_voxel_cells.upload(batch.membership->cells);
        g->telemetry.pair_bytes += (batch.membership->offsets.size() + batch.membership->cells.size()) * sizeof(unsigned int);
        g->pair_membership = batch.membership;
    }
    const pair_view view{
        batch.domain, g->pair_cells.upload(batch.cells), sync_cell_locations(g, batch), g->pair_centers.data,
        g->pair_voxel_reach.upload(batch.voxel_reach),
        g->pair_voxel_offsets.data, g->pair_voxel_cells.data,
        g->pair_neighbor_offsets.data, g->pair_neighbors.data,
        g->pair_affinities.upload(batch.affinities),
        batch.affinity_overrides.empty() ? nullptr : g->pair_affinity_overrides.upload(batch.affinity_overrides),
        batch.types
    };
    g->pair_results.reserve(count);
    constexpr unsigned int threads = 128;
    const auto blocks = (count + threads - 1) / threads;
    evaluate_pair_forces<<<blocks, threads>>>(view, g->pair_results.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->pair_results.download(batch.results);
    prepare_contact_offsets(batch);
    if (!batch.contact_cells.empty())
    {
        const auto* offsets = build_device_contact_offsets(g, count);
        g->pair_contacts.reserve(batch.contact_cells.size());
        write_pair_contacts<<<blocks, threads>>>(view, count, offsets, g->pair_contacts.data);
        CUDA_CHECK(cudaGetLastError());
        g->pair_contacts.download(batch.contact_cells);
    }
    g->telemetry.pair_forces += count;
    g->telemetry.pair_bytes += count * (sizeof(gpu_pair_cell) + sizeof(gpu_pair_result)) +
                    (batch.voxel_reach.size() + batch.affinities.size()) * sizeof(double) +
                    batch.affinity_overrides.size() * sizeof(unsigned int);
    g->telemetry.pair_bytes += batch.contact_cells.size() * sizeof(unsigned int);
}

static __global__ void propose_interaction_rows(const gpu_interaction_cell* cells, const gpu_interaction_rates* rates,
                                                 unsigned int types, const unsigned int* offsets, const unsigned int* contacts,
                                                 gpu_interaction_result* results, unsigned long long* claims, std::size_t count,
                                                 double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto result = propose_interactions(i, cells, rates, types, offsets, contacts, dt, seed, step);
    results[i] = result;
    if (result.ingest != gpu_no_contact)
        atomicMin(claims + result.ingest, claim_key(cells[i].id, false));
    if (result.fuse != gpu_no_contact)
        atomicMin(claims + result.fuse, claim_key(cells[i].id, true));
}

static __global__ void resolve_interaction_rows(const gpu_interaction_cell* cells, const unsigned long long* claims,
                                                 gpu_interaction_result* results, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        filter_interaction_claims(results[i], cells[i].id, claims);
}

void gpu_resolve_interactions(gpu_field* g, const gpu_pair_batch& pairs, gpu_interaction_batch& batch,
                              double dt, unsigned int seed, std::uint64_t step)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->interaction_cells.upload(batch.cells);
    const auto* rates = g->interaction_rates.upload(batch.rates);
    // Continuing attacks can still run when the contact graph is empty.
    const auto* offsets = pairs.contact_cells.empty() ? nullptr : g->pair_contact_offsets.data;
    g->interaction_results.reserve(count);
    g->interaction_claims.reserve(count);
    CUDA_CHECK(cudaMemsetAsync(g->interaction_claims.data, 0xff, count * sizeof(unsigned long long)));
    constexpr unsigned int threads = 128;
    const auto blocks = (count + threads - 1) / threads;
    propose_interaction_rows<<<blocks, threads>>>(cells, rates, batch.types, offsets, g->pair_contacts.data,
        g->interaction_results.data, g->interaction_claims.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    resolve_interaction_rows<<<blocks, threads>>>(cells, g->interaction_claims.data, g->interaction_results.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->interaction_results.download(batch.results);
    g->telemetry.interaction_bytes += count * (sizeof(gpu_interaction_cell) + sizeof(gpu_interaction_result)) +
        batch.rates.size() * sizeof(gpu_interaction_rates);
}

static __global__ void evaluate_attachment_rows(pair_view view, const gpu_attachment_rates* rates,
                                                 const unsigned int* offsets, const unsigned int* contact_offsets,
                                                 const unsigned int* contacts, unsigned char* attach, unsigned char* detach,
                                                 std::size_t count, double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        propose_attachments(view, i, rates, offsets, contact_offsets, contacts, attach, detach, dt, seed, step);
}

void gpu_propose_attachments(gpu_field* g, const gpu_pair_batch& pairs, gpu_attachment_batch& springs,
                             double dt, unsigned int seed, std::uint64_t step)
{
    const auto count = pairs.cells.size();
    springs.attach.resize(pairs.contact_cells.size());
    springs.detach.resize(springs.targets.size());
    if (count == 0 || (springs.attach.empty() && springs.detach.empty()))
        return;
    pair_view view{};
    view.cells = g->pair_cells.data;
    view.affinities = g->pair_affinities.data;
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : g->pair_affinity_overrides.data;
    view.types = pairs.types;
    const auto* rates = g->attachment_rates.upload(springs.rates);
    const auto* offsets = g->spring_offsets.upload(springs.offsets);
    const auto* contact_offsets = pairs.contact_cells.empty() ? nullptr : g->pair_contact_offsets.data;
    g->attachment_proposals.reserve(springs.attach.size());
    g->detachment_proposals.reserve(springs.detach.size());
    constexpr unsigned int threads = 128;
    evaluate_attachment_rows<<<(count + threads - 1) / threads, threads>>>(
        view, rates, offsets, contact_offsets, g->pair_contacts.data, g->attachment_proposals.data,
        g->detachment_proposals.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->attachment_proposals.download(springs.attach);
    g->detachment_proposals.download(springs.detach);
    g->telemetry.spring_bytes += springs.rates.size() * sizeof(gpu_attachment_rates) +
                    springs.offsets.size() * sizeof(unsigned int) + springs.attach.size() + springs.detach.size();
}

static __global__ void update_pair_springs(pair_view view, gpu_pair_result* pairs, const gpu_pair_motion_input* motion,
                                            const double* elasticity, const unsigned int* offsets,
                                            const unsigned int* targets, gpu_spring_velocity* velocities, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        velocities[i] = apply_pair_springs(view, i, pairs[i], motion[i], elasticity, offsets, targets);
}

void gpu_apply_pair_springs(gpu_field* g, gpu_pair_batch& pairs, gpu_spring_batch& springs)
{
    const auto count = pairs.cells.size();
    if (count == 0 || springs.targets.empty())
        return;
    pair_view view{};
    view.cells = g->pair_cells.data;
    view.positions = g->cell_locations.data;
    view.affinities = g->pair_affinities.data;
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : g->pair_affinity_overrides.data;
    view.types = pairs.types;
    const auto* motion = g->pair_motion_inputs.upload(pairs.motion_inputs);
    const auto* elasticity = g->spring_elasticity.upload(springs.elasticity);
    const auto* offsets = g->spring_offsets.upload(springs.offsets);
    const auto* targets = g->spring_targets.upload(springs.targets);
    springs.velocities.resize(count);
    g->spring_velocities.reserve(count);
    constexpr unsigned int threads = 128;
    update_pair_springs<<<(count + threads - 1) / threads, threads>>>(
        view, g->pair_results.data, motion, elasticity, offsets, targets, g->spring_velocities.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->spring_velocities.download(springs.velocities);
    for (std::size_t i = 0; i < count; ++i)
        std::copy_n(springs.velocities[i].components, 3, pairs.results[i].velocity);
    pairs.velocity_includes_motility = true;
    g->telemetry.spring_bytes += count * (sizeof(gpu_pair_motion_input) + sizeof(gpu_spring_velocity) + sizeof(double)) +
                    (springs.offsets.size() + springs.targets.size()) * sizeof(unsigned int);
}

static __global__ void integrate_pair_motion_rows(gpu_motion_step step, const gpu_pair_cell* cells,
                                                   gpu_cell_location* locations, const gpu_pair_result* pairs,
                                                   const gpu_pair_motion_input* inputs, std::size_t count,
                                                   bool velocity_includes_motility)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        locations[i] = integrate_pair_motion(step, cells[i], locations[i], pairs[i], inputs[i], velocity_includes_motility);
}

void gpu_integrate_pair_motion(gpu_field* g, const gpu_motion_step& step, gpu_pair_batch& batch)
{
    const auto count = batch.motion_inputs.size();
    batch.motion_outputs.resize(count);
    if (count == 0)
        return;
    const auto* inputs = batch.velocity_includes_motility ? g->pair_motion_inputs.data
        : g->pair_motion_inputs.upload(batch.motion_inputs);
    constexpr unsigned int threads = 128;
    integrate_pair_motion_rows<<<(count + threads - 1) / threads, threads>>>(
        step, g->pair_cells.data, g->cell_locations.data, g->pair_results.data, inputs, count, batch.velocity_includes_motility);
    CUDA_CHECK(cudaGetLastError());
    g->cell_locations.download(batch.motion_outputs);
    g->pair_motion_owner = &batch;
    batch.motion_epoch = ++g->pair_motion_epoch;
    const auto bytes = count * (sizeof(gpu_cell_location) +
        (batch.velocity_includes_motility ? 0 : sizeof(gpu_pair_motion_input)));
    g->telemetry.shared_motion_updates += count;
    g->telemetry.shared_motion_bytes += bytes;
    g->telemetry.motion_updates += count;
    g->telemetry.motion_bytes += bytes;
}

static __global__ void integrate_cell_motion(gpu_motion_step step, gpu_motion_row* rows, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        integrate_motion(step, rows[i]);
}

void gpu_integrate_motion(gpu_field* g, const gpu_motion_step& step, std::vector<gpu_motion_row>& rows)
{
    if (rows.empty())
        return;
    if (rows.size() > g->motion_capacity)
    {
        const auto capacity = rows.size() + rows.size() / 2;
        g->motion_capacity = 0;
        replace_device_allocation(g->d_motion_rows, capacity);
        g->motion_capacity = capacity;
    }
    const auto bytes = rows.size() * sizeof(gpu_motion_row);
    CUDA_CHECK(cudaMemcpy(g->d_motion_rows, rows.data(), bytes, cudaMemcpyHostToDevice));
    constexpr unsigned int threads = 128;
    integrate_cell_motion<<<(rows.size() + threads - 1) / threads, threads>>>(step, g->d_motion_rows, rows.size());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(rows.data(), g->d_motion_rows, bytes, cudaMemcpyDeviceToHost));
    g->telemetry.motion_updates += rows.size();
    g->telemetry.motion_bytes += 2 * bytes;
}

static __global__ void update_motility(const double* field, unsigned int nx, unsigned int ny,
                                       unsigned int nz, unsigned int nv, gpu_gradient_spacing spacing,
                                       const gpu_motility_input* inputs, const double* weights,
                                       gpu_motility_output* outputs, std::size_t count, gpu_motility_random random)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        compute_motility(field, nx, ny, nz, nv, spacing, inputs[i], weights, outputs[i], random);
}

void gpu_compute_motility(gpu_field* g, gpu_gradient_spacing spacing,
                          const std::vector<gpu_motility_input>& inputs,
                          const std::vector<double>& weights,
                          std::vector<gpu_motility_output>& results, gpu_motility_random random)
{
    results.resize(inputs.size());
    if (inputs.empty())
        return;
    if (inputs.size() > g->motility_capacity)
    {
        const auto capacity = inputs.size() + inputs.size() / 2;
        g->motility_capacity = 0;
        release_device_allocation(g->d_motility_inputs);
        release_device_allocation(g->d_motility_outputs);
        replace_device_allocation(g->d_motility_inputs, capacity);
        replace_device_allocation(g->d_motility_outputs, capacity);
        g->motility_capacity = capacity;
    }
    if (weights.size() > g->motility_weight_capacity)
    {
        const auto capacity = weights.size() + weights.size() / 2;
        g->motility_weight_capacity = 0;
        replace_device_allocation(g->d_motility_weights, capacity);
        g->motility_weight_capacity = capacity;
    }
    const auto input_bytes = inputs.size() * sizeof(gpu_motility_input);
    const auto weight_bytes = weights.size() * sizeof(double);
    const auto output_bytes = results.size() * sizeof(gpu_motility_output);
    CUDA_CHECK(cudaMemcpy(g->d_motility_inputs, inputs.data(), input_bytes, cudaMemcpyHostToDevice));
    if (weight_bytes)
        CUDA_CHECK(cudaMemcpy(g->d_motility_weights, weights.data(), weight_bytes, cudaMemcpyHostToDevice));
    constexpr unsigned int threads = 128;
    update_motility<<<(inputs.size() + threads - 1) / threads, threads>>>(
        g->d_gradient_snapshot, g->p.nx, g->p.ny, g->p.nz, g->p.nv, spacing,
        g->d_motility_inputs, g->d_motility_weights, g->d_motility_outputs, inputs.size(), random);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(results.data(), g->d_motility_outputs, output_bytes, cudaMemcpyDeviceToHost));
    g->telemetry.motility_updates += inputs.size();
    g->telemetry.motility_bytes += input_bytes + weight_bytes + output_bytes;
}

void gpu_capture_gradients(gpu_field* g, gpu_gradient_spacing spacing,
                           const std::vector<unsigned int>& voxels, std::vector<double>& values)
{
    const auto field_bytes = static_cast<std::size_t>(g->p.nv) * g->p.ns * sizeof(double);
    if (!g->d_gradient_snapshot)
        replace_device_allocation(g->d_gradient_snapshot, field_bytes / sizeof(double));
    const auto count = voxels.size() * g->p.ns;
    values.resize(3 * count);
    if (voxels.size() > g->gradient_capacity)
    {
        g->gradient_capacity = 0;
        release_device_allocation(g->d_gradient_voxels);
        release_device_allocation(g->d_gradient_values);
        replace_device_allocation(g->d_gradient_voxels, voxels.size());
        replace_device_allocation(g->d_gradient_values, values.size());
        g->gradient_capacity = voxels.size();
    }
    CUDA_CHECK(cudaMemcpyAsync(g->d_gradient_snapshot, g->d_soa, field_bytes, cudaMemcpyDeviceToDevice));
    if (!count)
        return;
    const auto request_bytes = voxels.size() * sizeof(unsigned int);
    CUDA_CHECK(cudaMemcpy(g->d_gradient_voxels, voxels.data(), request_bytes, cudaMemcpyHostToDevice));
    constexpr unsigned int threads = 128;
    gather_gradients<<<(count + threads - 1) / threads, threads>>>(
        g->d_gradient_snapshot, g->p.nx, g->p.ny, g->p.nz, g->p.nv, g->p.ns,
        g->d_gradient_voxels, count, spacing, g->d_gradient_values);
    CUDA_CHECK(cudaGetLastError());
    const auto result_bytes = values.size() * sizeof(double);
    CUDA_CHECK(cudaMemcpy(values.data(), g->d_gradient_values, result_bytes, cudaMemcpyDeviceToHost));
    g->telemetry.gradient_bytes += request_bytes + result_bytes;
}

void gpu_download_gradient_snapshot(gpu_field* g, double* host_soa)
{
    const auto bytes = static_cast<std::size_t>(g->p.nv) * g->p.ns * sizeof(double);
    CUDA_CHECK(cudaMemcpy(host_soa, g->d_gradient_snapshot, bytes, cudaMemcpyDeviceToHost));
    g->telemetry.gradient_bytes += bytes;
    ++g->telemetry.gradient_snapshot_downloads;
}
void gpu_set_dirichlet( gpu_field* g, const char* host_mask )
{
    if( !host_mask ) { release_device_allocation(g->d_dirichlet); return; }
    if( !g->d_dirichlet ) replace_device_allocation(g->d_dirichlet, g->p.nv);
    CUDA_CHECK( cudaMemcpy( g->d_dirichlet, host_mask, g->p.nv, cudaMemcpyHostToDevice ) );
}

// --- secretion / uptake -----------------------------------------------------
