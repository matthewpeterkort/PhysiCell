
static void check_cuda(cudaError_t status, const char* operation, const char* file, int line)
{
    if (status == cudaSuccess)
        return;
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("[BioFVM-CUDA] ") + operation + " failed at " + file + ":" +
                             std::to_string(line) + ": " + cudaGetErrorString(status));
}

#define CUDA_CHECK(call)                                                       \
    check_cuda((call), #call, __FILE__, __LINE__)

template<class T>
static void free_device_allocation(T*& pointer) noexcept
{
    if (pointer)
        cudaFree(pointer);
    pointer = nullptr;
}

template<class T>
static void release_device_allocation(T*& pointer)
{
    if (pointer)
        CUDA_CHECK(cudaFree(pointer));
    pointer = nullptr;
}

template<class T>
static void replace_device_allocation(T*& pointer, std::size_t count)
{
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::length_error("CUDA allocation size overflows size_t");
    release_device_allocation(pointer);
    CUDA_CHECK(cudaMalloc(&pointer, count * sizeof(T)));
}

void gpu_finish_pending_work()
{
    CUDA_CHECK(cudaDeviceSynchronize());
}

template<class T>
struct device_buffer
{
    T* data = nullptr;
    std::size_t capacity = 0;

    device_buffer() = default;
    device_buffer(const device_buffer&) = delete;
    device_buffer& operator=(const device_buffer&) = delete;

    device_buffer(device_buffer&& other) noexcept
        : data(std::exchange(other.data, nullptr)), capacity(std::exchange(other.capacity, 0))
    {}

    device_buffer& operator=(device_buffer&& other) noexcept
    {
        if (this != &other)
        {
            free_device_allocation(data);
            data = std::exchange(other.data, nullptr);
            capacity = std::exchange(other.capacity, 0);
        }
        return *this;
    }

    ~device_buffer() { free_device_allocation(data); }

    void reserve(std::size_t count, bool grow = true)
    {
        if (count > capacity)
        {
            const auto new_capacity = count + (grow ? count / 2 : 0);
            if (new_capacity < count || new_capacity > std::numeric_limits<std::size_t>::max() / sizeof(T))
                throw std::length_error("CUDA buffer capacity overflows size_t");
            capacity = 0;
            replace_device_allocation(data, new_capacity);
            capacity = new_capacity;
        }
    }

    const T* upload(const std::vector<T>& values)
    {
        reserve(values.size());
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
        return data;
    }

    void download(std::vector<T>& values) const
    {
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(values.data(), data, values.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct gpu_field
{
    gpu_field() = default;
    gpu_field(const gpu_field&) = delete;
    gpu_field& operator=(const gpu_field&) = delete;

    ~gpu_field() noexcept
    {
        free_device_allocation(d_soa);
        free_device_allocation(d_tmp);
        free_device_allocation(d_c1);
        free_device_allocation(d_denom_x);
        free_device_allocation(d_cx);
        free_device_allocation(d_denom_y);
        free_device_allocation(d_cy);
        free_device_allocation(d_denom_z);
        free_device_allocation(d_cz);
        free_device_allocation(d_diff_subs);
        free_device_allocation(d_nodiff_subs);
        free_device_allocation(d_nodiff_decay);
        free_device_allocation(d_dirichlet);
        free_device_allocation(d_sec_keys);
        free_device_allocation(d_sec_t1);
        free_device_allocation(d_sec_t2);
        free_device_allocation(d_sec_ex);
        free_device_allocation(d_gradient_snapshot);
        free_device_allocation(d_gradient_voxels);
        free_device_allocation(d_gradient_values);
        free_device_allocation(d_motility_inputs);
        free_device_allocation(d_motility_outputs);
        free_device_allocation(d_motility_weights);
        free_device_allocation(d_motion_rows);
    }

    gpu_telemetry telemetry;
    struct { unsigned int nx, ny, nz, ns, nv; } p{};

    // Authoritative density buffer on device, SoA: d_soa[s*nv + v].
    double* d_soa = nullptr;
    // Scratch buffer of equal size, used as the destination of transposes.
    double* d_tmp = nullptr;

    // Coefficient arrays on device (flattened [coord*ns + s]).
    double* d_c1 = nullptr;
    double* d_denom_x = nullptr; double* d_cx = nullptr;
    double* d_denom_y = nullptr; double* d_cy = nullptr;
    double* d_denom_z = nullptr; double* d_cz = nullptr;

    unsigned int* d_diff_subs = nullptr;   unsigned int nd = 0;
    unsigned int* d_nodiff_subs = nullptr; unsigned int nn = 0;
    double*       d_nodiff_decay = nullptr;

    char* d_dirichlet = nullptr; // length nv, or null if none

    // Secretion batch scratch (grown on demand; capacity in cells).
    std::uint64_t* d_sec_keys = nullptr;
    double* d_sec_t1 = nullptr;
    double* d_sec_t2 = nullptr;
    double* d_sec_ex = nullptr;
    unsigned int sec_capacity = 0;
    bool secretion_uploaded = false;
    secretion_layout sec_layout;
    device_buffer<std::uint64_t> sec_replacement;
    device_buffer<unsigned int> sec_mask, sec_changed_voxels;
    bool sec_mask_initialized = false;

    double* d_gradient_snapshot = nullptr;
    unsigned int* d_gradient_voxels = nullptr;
    double* d_gradient_values = nullptr;
    std::size_t gradient_capacity = 0;
    gpu_motility_input* d_motility_inputs = nullptr;
    gpu_motility_output* d_motility_outputs = nullptr;
    double* d_motility_weights = nullptr;
    std::size_t motility_capacity = 0;
    std::size_t motility_weight_capacity = 0;
    gpu_motion_row* d_motion_rows = nullptr;
    std::size_t motion_capacity = 0;
    device_buffer<gpu_pair_cell> pair_cells;
    device_buffer<gpu_cell_location> cell_locations;
    const gpu_pair_batch* pair_motion_owner = nullptr;
    std::size_t pair_motion_epoch = 0;
    device_buffer<gpu_pair_voxel_center> pair_centers;
    device_buffer<double> pair_voxel_reach;
    device_buffer<unsigned int> pair_voxel_offsets, pair_voxel_cells, pair_neighbor_offsets, pair_neighbors;
    std::shared_ptr<const gpu_pair_topology> pair_topology;
    std::shared_ptr<const gpu_pair_membership> pair_membership;
    device_buffer<double> pair_affinities;
    device_buffer<unsigned int> pair_affinity_overrides;
    device_buffer<gpu_pair_result> pair_results;
    device_buffer<gpu_pair_motion_input> pair_motion_inputs;
    device_buffer<double> spring_elasticity;
    device_buffer<unsigned int> spring_offsets, spring_targets;
    device_buffer<gpu_spring_velocity> spring_velocities;
    device_buffer<gpu_attachment_rates> attachment_rates;
    device_buffer<unsigned char> attachment_proposals, detachment_proposals;
    device_buffer<unsigned int> pair_contact_offsets, pair_contacts;
    device_buffer<unsigned char> pair_contact_scan_scratch;
    device_buffer<gpu_rule_signal> rule_signals;
    device_buffer<gpu_rule> rules;
    device_buffer<gpu_rule_job> rule_jobs;
    device_buffer<double> rule_values;
    device_buffer<gpu_phenotype_input> phenotype_inputs;
    device_buffer<gpu_phenotype_output> phenotype_results;
    device_buffer<gpu_lifecycle_cell> lifecycle_cells;
    device_buffer<gpu_cycle_link> lifecycle_links;
    device_buffer<gpu_death_choice> lifecycle_deaths;
    device_buffer<gpu_lifecycle_result> lifecycle_results;
    device_buffer<gpu_transformation_cell> transformation_cells;
    device_buffer<double> transformation_rates;
    device_buffer<int> transformation_targets;
    device_buffer<gpu_division_input> division_inputs;
    device_buffer<gpu_division_output> division_results;
    device_buffer<gpu_interaction_cell> interaction_cells;
    device_buffer<gpu_interaction_rates> interaction_rates;
    device_buffer<gpu_interaction_result> interaction_results;
    device_buffer<unsigned long long> interaction_claims;
};

static double* dev_alloc_copy( const std::vector<double>& v )
{
    if( v.empty() ) return nullptr;
    double* d = nullptr;
    replace_device_allocation(d, v.size());
    try
    {
        CUDA_CHECK( cudaMemcpy( d, v.data(), v.size()*sizeof(double), cudaMemcpyHostToDevice ) );
    }
    catch (...)
    {
        cudaFree(d);
        throw;
    }
    return d;
}
static unsigned int* dev_alloc_copy_u( const std::vector<unsigned int>& v )
{
    if( v.empty() ) return nullptr;
    unsigned int* d = nullptr;
    replace_device_allocation(d, v.size());
    try
    {
        CUDA_CHECK( cudaMemcpy( d, v.data(), v.size()*sizeof(unsigned int), cudaMemcpyHostToDevice ) );
    }
    catch (...)
    {
        cudaFree(d);
        throw;
    }
    return d;
}

gpu_field* gpu_field_alloc( const gpu_solver_params& params )
{
    auto g = std::make_unique<gpu_field>();
    g->p = {params.nx, params.ny, params.nz, params.ns, params.nv};
    if (params.ns && static_cast<std::size_t>(params.nv) > std::numeric_limits<std::size_t>::max() / params.ns)
        throw std::length_error("CUDA field dimensions overflow size_t");
    const auto elements = static_cast<std::size_t>(params.nv) * params.ns;
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::length_error("CUDA field byte size overflows size_t");
    replace_device_allocation(g->d_soa, elements);
    if (!params.diff_subs.empty())
        replace_device_allocation(g->d_tmp, elements);

    g->d_c1      = dev_alloc_copy( params.c1 );
    g->d_denom_x = dev_alloc_copy( params.denom_x ); g->d_cx = dev_alloc_copy( params.cx );
    g->d_denom_y = dev_alloc_copy( params.denom_y ); g->d_cy = dev_alloc_copy( params.cy );
    g->d_denom_z = dev_alloc_copy( params.denom_z ); g->d_cz = dev_alloc_copy( params.cz );

    g->d_diff_subs   = dev_alloc_copy_u( params.diff_subs );   g->nd = params.diff_subs.size();
    g->d_nodiff_subs = dev_alloc_copy_u( params.nodiff_subs ); g->nn = params.nodiff_subs.size();
    g->d_nodiff_decay = dev_alloc_copy( params.nodiff_decay );
    return g.release();
}

void gpu_field_free( gpu_field* g )
{
    delete g;
}

static __global__ void fill_field_plane(double* plane, unsigned int voxels, double value)
{
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < voxels)
        plane[index] = value;
}

void gpu_fill_field(gpu_field* g, const std::vector<double>& values)
{
    if (values.size() != g->p.ns)
        throw std::invalid_argument("Initial field needs one value per substrate");
    constexpr unsigned int threads = 256;
    const auto blocks = static_cast<unsigned int>((static_cast<std::size_t>(g->p.nv) + threads - 1) / threads);
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
        fill_field_plane<<<blocks, threads>>>(g->d_soa + static_cast<std::size_t>(substrate) * g->p.nv,
            g->p.nv, values[substrate]);
    CUDA_CHECK(cudaGetLastError());
}

void gpu_upload( gpu_field* g, const double* host_soa )
{
    const size_t bytes = (size_t)g->p.nv * g->p.ns * sizeof(double);
    CUDA_CHECK( cudaMemcpy( g->d_soa, host_soa, bytes, cudaMemcpyHostToDevice ) );
    g->telemetry.uploads++; g->telemetry.field_bytes += bytes;
}
void gpu_download( gpu_field* g, double* host_soa )
{
    const size_t bytes = (size_t)g->p.nv * g->p.ns * sizeof(double);
    CUDA_CHECK( cudaMemcpy( host_soa, g->d_soa, bytes, cudaMemcpyDeviceToHost ) );
    g->telemetry.downloads++; g->telemetry.field_bytes += bytes;
}

void gpu_download_field_slice(gpu_field* g, unsigned int first, unsigned int count, double* host_soa)
{
    const auto width = static_cast<std::size_t>(count) * sizeof(double);
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
    {
        const auto* src = g->d_soa + static_cast<std::size_t>(substrate) * g->p.nv + first;
        CUDA_CHECK(cudaMemcpy(host_soa + static_cast<std::size_t>(substrate) * count, src,
                              width, cudaMemcpyDeviceToHost));
    }
    g->telemetry.downloads += first == 0;
    g->telemetry.field_bytes += width * g->p.ns;
}

static __global__ void gather_gradients(const double* field, unsigned int nx, unsigned int ny,
                                        unsigned int nz, unsigned int nv, unsigned int ns,
                                        const unsigned int* voxels, std::size_t count,
                                        gpu_gradient_spacing spacing, double* values)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    sample_gradient(field, nx, ny, nz, nv, voxels[i / ns], i % ns, spacing, values + 3 * i);
}

static __global__ void update_phenotype_rows(const gpu_phenotype_input* inputs, gpu_phenotype_output* results,
                                              std::size_t count, double dt)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = update_phenotype_values(inputs[i], dt);
}

void gpu_update_phenotype(gpu_field* g, double dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->phenotype_inputs.upload(inputs);
    g->phenotype_results.reserve(count);
    constexpr unsigned int threads = 128;
    update_phenotype_rows<<<(count + threads - 1) / threads, threads>>>(rows, g->phenotype_results.data, count, dt);
    CUDA_CHECK(cudaGetLastError());
    g->phenotype_results.download(results);
    g->telemetry.phenotype_bytes += count * (sizeof(gpu_phenotype_input) + sizeof(gpu_phenotype_output));
}

static __global__ void compute_division_rows(const gpu_division_input* inputs, gpu_division_output* results,
                                              std::size_t count, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = compute_division_displacement(inputs[i], seed, step);
}

void gpu_compute_division_displacements(gpu_field* g, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->division_inputs.upload(inputs);
    g->division_results.reserve(count);
    constexpr unsigned int threads = 128;
    compute_division_rows<<<(count + threads - 1) / threads, threads>>>(
        rows, g->division_results.data, count, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->division_results.download(results);
    g->telemetry.lifecycle_bytes += count * (sizeof(gpu_division_input) + sizeof(gpu_division_output));
}

static __global__ void select_transformation_rows(const gpu_transformation_cell* cells, const double* rates,
                                                   int* targets, std::size_t count, double dt,
                                                   unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        targets[i] = select_transformation(cells[i], rates, dt, seed, step);
}

void gpu_evaluate_transformations(gpu_field* g, double dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch)
{
    const auto count = batch.cells.size();
    batch.targets.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->transformation_cells.upload(batch.cells);
    const auto* rates = g->transformation_rates.upload(batch.rates);
    g->transformation_targets.reserve(count);
    constexpr unsigned int threads = 128;
    select_transformation_rows<<<(count + threads - 1) / threads, threads>>>(
        cells, rates, g->transformation_targets.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->transformation_targets.download(batch.targets);
    g->telemetry.lifecycle_bytes += count * (sizeof(gpu_transformation_cell) + sizeof(int)) + batch.rates.size() * sizeof(double);
}

static __global__ void evaluate_lifecycle_rows(const gpu_lifecycle_cell* cells, const gpu_cycle_link* links,
                                                const gpu_death_choice* deaths, gpu_lifecycle_result* results,
                                                std::size_t count, double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = evaluate_lifecycle(cells[i], links, deaths, dt, seed, step);
}

void gpu_evaluate_lifecycle(gpu_field* g, double dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->lifecycle_cells.upload(batch.cells);
    const auto* links = g->lifecycle_links.upload(batch.links);
    const auto* deaths = g->lifecycle_deaths.upload(batch.deaths);
    g->lifecycle_results.reserve(count);
    constexpr unsigned int threads = 128;
    evaluate_lifecycle_rows<<<(count + threads - 1) / threads, threads>>>(
        cells, links, deaths, g->lifecycle_results.data, count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->lifecycle_results.download(batch.results);
    g->telemetry.lifecycle_bytes += count * (sizeof(gpu_lifecycle_cell) + sizeof(gpu_lifecycle_result)) +
        batch.links.size() * sizeof(gpu_cycle_link) + batch.deaths.size() * sizeof(gpu_death_choice);
}

static __global__ void evaluate_rule_jobs(const double* density, unsigned int voxels,
                                           const gpu_rule_signal* signals, const gpu_rule* rules,
                                           const gpu_rule_job* jobs, double* values, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = evaluate_density_rule(density, voxels, signals, rules[jobs[i].rule], jobs[i]);
}

void gpu_evaluate_rules(gpu_field* g, gpu_rule_batch& batch)
{
    const auto count = batch.jobs.size();
    batch.values.resize(count);
    if (count == 0)
        return;
    const auto* signals = g->rule_signals.upload(batch.signals);
    const auto* rules = g->rules.upload(batch.rules);
    const auto* jobs = g->rule_jobs.upload(batch.jobs);
    g->rule_values.reserve(count);
    constexpr unsigned int threads = 128;
    evaluate_rule_jobs<<<(count + threads - 1) / threads, threads>>>(
        g->d_soa, g->p.nv, signals, rules, jobs, g->rule_values.data, count);
    CUDA_CHECK(cudaGetLastError());
    g->rule_values.download(batch.values);
    g->telemetry.rule_evaluations += count;
    g->telemetry.rule_bytes += batch.signals.size() * sizeof(gpu_rule_signal) + batch.rules.size() * sizeof(gpu_rule) +
                    count * (sizeof(gpu_rule_job) + sizeof(double));
}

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

static __global__ void build_motion_secretion_keys(const gpu_cell_location* locations,
                                                    std::uint64_t* keys, std::size_t count)
{
    const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < count)
        keys[row] = gpu_secretion_key(static_cast<unsigned int>(locations[row].diffusion_voxel),
                                      static_cast<unsigned int>(row));
}

// The sorted base stays immutable. Disable its affected voxel groups by marking their heads.
__global__ void k_mask_secretion_voxels(const std::uint64_t* base, std::size_t rows,
                                       const unsigned int* voxels, std::size_t count,
                                       unsigned int* mask)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread >= count)
        return;
    const auto voxel = voxels[thread];
    std::size_t lo = 0;
    std::size_t hi = rows;
    while (lo < hi)
    {
        const auto mid = lo + (hi - lo) / 2;
        if ((base[mid] >> 32) < voxel)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < rows && (base[lo] >> 32) == voxel)
        atomicOr(mask + lo / 32, 1u << (lo % 32));
}

// One thread per occupied voxel and substrate. Apply each voxel's cells in
// the same order as the CPU path, including when uptake makes updates noncommutative.
__global__ void k_secretion(double* soa, unsigned int nv, unsigned int ns,
                           const std::uint64_t* base, std::size_t base_rows,
                           const std::uint64_t* replacement, std::size_t replacement_rows,
                           const unsigned int* mask, const double* t1, const double* t2, const double* ex)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto slot = thread / ns;
    if (slot >= base_rows + replacement_rows)
        return;
    const bool from_base = slot < base_rows;
    const auto first = from_base ? slot : slot - base_rows;
    const auto* keys = from_base ? base : replacement;
    const auto rows = from_base ? base_rows : replacement_rows;
    const auto voxel = static_cast<unsigned int>(keys[first] >> 32);
    if (first != 0 && (keys[first - 1] >> 32) == voxel)
        return;
    if (from_base && mask && (mask[first / 32] & (1u << (first % 32))))
        return;
    const auto substrate = thread % ns;
    auto& density = soa[static_cast<std::size_t>(substrate) * nv + voxel];
    double value = density;
    for (auto cell = first; cell < rows && (keys[cell] >> 32) == voxel; ++cell)
    {
        const auto row = static_cast<unsigned int>(keys[cell]);
        const auto index = static_cast<std::size_t>(row) * ns + substrate;
        value = (value + t1[index]) / t2[index] + (ex ? ex[index] : 0.0);
    }
    density = value;
}

static void ensure_sec_capacity( gpu_field* g, unsigned int n, unsigned int ns )
{
    if( n <= g->sec_capacity ) return;
    g->sec_capacity = 0;
    g->secretion_uploaded = false;
    release_device_allocation(g->d_sec_keys);
    release_device_allocation(g->d_sec_t1);
    release_device_allocation(g->d_sec_t2);
    release_device_allocation(g->d_sec_ex);
    replace_device_allocation(g->d_sec_keys, n);
    const auto elements = static_cast<std::size_t>(n) * ns;
    replace_device_allocation(g->d_sec_t1, elements);
    replace_device_allocation(g->d_sec_t2, elements);
    g->sec_capacity = n;
}

static void upload_secretion_rows(gpu_field* g, const gpu_secretion_batch& batch,
                                  std::size_t first, std::size_t last, bool copy_export)
{
    const auto offset = first * g->p.ns;
    const auto bytes = (last - first) * g->p.ns * sizeof(double);
    CUDA_CHECK(cudaMemcpy(g->d_sec_t1 + offset, batch.temp1.data() + offset, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_sec_t2 + offset, batch.temp2.data() + offset, bytes, cudaMemcpyHostToDevice));
    g->telemetry.secretion_bytes += 2 * bytes;
    if (copy_export)
    {
        CUDA_CHECK(cudaMemcpy(g->d_sec_ex + offset, batch.temp_export2.data() + offset, bytes, cudaMemcpyHostToDevice));
        g->telemetry.secretion_bytes += bytes;
    }
}

void gpu_apply_secretion(gpu_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion)
{
    if (!batch.has_export && g->d_sec_ex)
    {
        release_device_allocation(g->d_sec_ex);
    }
    if (batch.keys.empty())
    {
        g->secretion_uploaded = false;
        return;
    }
    const auto ns = g->p.ns;
    const auto rows = static_cast<unsigned int>(batch.keys.size());
    ensure_sec_capacity(g, rows, ns);
    const bool new_export_column = batch.has_export && !g->d_sec_ex;
    if (new_export_column)
    {
        replace_device_allocation(g->d_sec_ex, static_cast<std::size_t>(g->sec_capacity) * ns);
        const auto bytes = batch.temp_export2.size() * sizeof(double);
        CUDA_CHECK(cudaMemcpy(g->d_sec_ex, batch.temp_export2.data(), bytes, cudaMemcpyHostToDevice));
        g->telemetry.secretion_bytes += bytes;
    }
    const bool copy_export_rows = batch.has_export && !new_export_column;
    auto& layout = g->sec_layout;
    const auto update = prepare_secretion_layout(layout, batch, layout_changed, !g->secretion_uploaded, g->telemetry);
    constexpr unsigned int block = 128;
    if (update == secretion_layout_update::rebuild)
    {
        if (motion_keys_match(g->pair_motion_owner, g->pair_motion_epoch, motion, batch.keys))
        {
            build_motion_secretion_keys<<<(batch.keys.size() + block - 1) / block, block>>>(
                g->cell_locations.data, g->d_sec_keys, batch.keys.size());
            CUDA_CHECK(cudaGetLastError());
            ++g->telemetry.secretion_motion_rebuilds;
        }
        else
        {
            const auto key_bytes = batch.keys.size() * sizeof(std::uint64_t);
            CUDA_CHECK(cudaMemcpy(g->d_sec_keys, batch.keys.data(), key_bytes, cudaMemcpyHostToDevice));
            g->telemetry.secretion_bytes += key_bytes;
        }
        const auto begin = thrust::device_pointer_cast(g->d_sec_keys);
        thrust::sort(begin, begin + rows);
        g->sec_mask_initialized = false;
    }
    else if (update == secretion_layout_update::patch)
    {
        if (!g->sec_mask_initialized)
        {
            const auto words = (layout.base_rows + 31) / 32;
            g->sec_mask.reserve(words);
            CUDA_CHECK(cudaMemsetAsync(g->sec_mask.data, 0, words * sizeof(unsigned int)));
            g->sec_mask_initialized = true;
        }
        const auto count = layout.changed_voxels.size();
        const auto* changed = g->sec_changed_voxels.upload(layout.changed_voxels);
        g->sec_replacement.upload(layout.replacement_keys);
        k_mask_secretion_voxels<<<(count + block - 1) / block, block>>>(g->d_sec_keys,
            layout.base_rows, changed, count, g->sec_mask.data);
        CUDA_CHECK(cudaGetLastError());
        g->telemetry.secretion_bytes += count * sizeof(unsigned int) +
                             layout.replacement_keys.size() * sizeof(std::uint64_t);
    }

    // Cap synchronous copy calls when changed rows are heavily fragmented.
    std::array<std::pair<std::size_t, std::size_t>, 16> ranges{};
    std::size_t range_count = 0;
    bool full_upload = !g->secretion_uploaded;
    if (!full_upload)
    {
        auto pos = batch.updated_rows.begin();
        const auto end = batch.updated_rows.end();
        while ((pos = std::find(pos, end, 1)) != end)
        {
            if (range_count == ranges.size())
            {
                full_upload = true;
                break;
            }
            const auto first = pos;
            pos = std::find(pos, end, 0);
            ranges[range_count++] = {
                static_cast<std::size_t>(first - batch.updated_rows.begin()),
                static_cast<std::size_t>(pos - batch.updated_rows.begin())
            };
        }
    }
    if (full_upload)
        upload_secretion_rows(g, batch, 0, rows, copy_export_rows);
    else
        for (std::size_t i = 0; i < range_count; ++i)
            upload_secretion_rows(g, batch, ranges[i].first, ranges[i].second, copy_export_rows);
    g->secretion_uploaded = true;
    const auto replacement_rows = layout.replacement_keys.size();
    const auto work = (layout.base_rows + replacement_rows) * ns;
    k_secretion<<<(work + block - 1) / block, block>>>(g->d_soa, g->p.nv, ns,
        g->d_sec_keys, layout.base_rows, g->sec_replacement.data, replacement_rows,
        g->sec_mask_initialized ? g->sec_mask.data : nullptr, g->d_sec_t1, g->d_sec_t2, g->d_sec_ex);
    CUDA_CHECK(cudaGetLastError());
}

// --- kernels ----------------------------------------------------------------

// Scalar decay for non-diffusing substrates: one thread per (voxel).
__global__ void k_decay( double* soa, unsigned int nv,
                         const unsigned int* nodiff, unsigned int nn,
                         const double* decay )
{
    unsigned int v = blockIdx.x*blockDim.x + threadIdx.x;
    if( v >= nv ) return;
    for( unsigned int si=0; si<nn; ++si )
        soa[ nodiff[si]*nv + v ] *= decay[si];
}

// Generic 1D Thomas sweep along the fastest (contiguous) axis of a layout where
// each "line" of length `n` is contiguous. One thread handles one (line,substrate)
// pair. `lines` = number of independent solves per substrate. Buffer layout is
// soa[s*nv + line*n + t], so a thread walks t=0..n-1 with stride 1.
// denom/c are flattened [t*ns + s].
__global__ void k_thomas_axis( double* soa, unsigned int nv, unsigned int ns,
                               unsigned int n, unsigned int lines,
                               const double* denom, const double* c,
                               const double* c1,
                               const unsigned int* diff, unsigned int nd )
{
    unsigned int tid = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned int total = lines * nd;
    if( tid >= total ) return;
    unsigned int line = tid / nd;
    unsigned int s    = diff[ tid % nd ];
    double* col = soa + (size_t)s*nv + (size_t)line*n;
    const double cs = c1[s];

    // forward elimination
    col[0] /= denom[ 0*ns + s ];
    for( unsigned int t=1; t<n; ++t )
        col[t] = ( col[t] + cs*col[t-1] ) / denom[ t*ns + s ];
    // back substitution
    for( int t=(int)n-2; t>=0; --t )
        col[t] -= c[ t*ns + s ] * col[(size_t)t+1];
}

// General axis-permuting transpose. The source buffer is stored so that the
// three logical axes (x,y,z) appear in slot order (slot0 = contiguous/fastest,
// then slot1, then slot2). `e0,e1,e2` are the EXTENTS of slots 0,1,2 and
// `ax0,ax1,ax2` say which logical axis (0=x,1=y,2=z) each slot is. The
// destination is always written in a layout chosen by the *destination* slot
// order given via the same (ax/e) describing dst — but to keep call sites
// unambiguous we always write CANONICAL output here: dst is laid out with
// dst-slot0..2 extents (de0,de1,de2) for logical axes (dax0,dax1,dax2).
// One thread per source voxel; gathers all substrates.
__global__ void k_permute( const double* src, double* dst,
                           unsigned int nv, unsigned int ns,
                           unsigned int e0, unsigned int e1, unsigned int e2,
                           int ax0, int ax1, int ax2,
                           unsigned int de0, unsigned int de1, unsigned int de2,
                           int dax0, int dax1, int dax2 )
{
    unsigned int v = blockIdx.x*blockDim.x + threadIdx.x;
    if( v >= nv ) return;
    // decode source slot indices
    unsigned int i0 = v % e0;
    unsigned int i1 = (v / e0) % e1;
    unsigned int i2 = v / ((size_t)e0*e1);
    // map to logical (x,y,z)
    unsigned int lx=0, ly=0, lz=0;
    unsigned int si[3] = { i0, i1, i2 };
    int          sa[3] = { ax0, ax1, ax2 };
    for( int k=0;k<3;++k ){ if(sa[k]==0) lx=si[k]; else if(sa[k]==1) ly=si[k]; else lz=si[k]; }
    // encode into destination slot order
    unsigned int dl[3]; // logical index per dst slot
    int          da[3] = { dax0, dax1, dax2 };
    for( int k=0;k<3;++k ){ dl[k] = (da[k]==0)?lx : (da[k]==1)?ly : lz; }
    unsigned int out = dl[0] + de0*( dl[1] + (size_t)de1*dl[2] );
    (void)de2;
    for( unsigned int s=0; s<ns; ++s )
        dst[ (size_t)s*nv + out ] = src[ (size_t)s*nv + v ];
}

__global__ void k_apply_dirichlet( double* /*soa*/, const char* /*mask*/, unsigned int /*nv*/ )
{
    // Dirichlet values are re-imposed on host between solves in this PoC; the
    // device hook is present for the GPU-resident extension. Intentionally a
    // no-op placeholder so the call site is stable.
}

static inline unsigned int grid_for( unsigned int total, unsigned int block )
{ return (total + block - 1) / block; }

static void enqueue_3D_LOD(gpu_field* g)
{
    const unsigned int nx=g->p.nx, ny=g->p.ny, nz=g->p.nz, ns=g->p.ns, nv=g->p.nv;
    const unsigned int B = 128;

    // 1) scalar decay for non-diffusing substrates
    if( g->nn > 0 )
        k_decay<<< grid_for(nv,B), B >>>( g->d_soa, nv, g->d_nodiff_subs, g->nn, g->d_nodiff_decay );

    if( g->nd > 0 )
    {
        // Layout notation: slots are (contiguous, mid, slow); each tagged with its
        // logical axis 0=x,1=y,2=z. Natural L0 = slots(x,y,z) extents(nx,ny,nz).

        // --- x-sweep in L0: x contiguous. lines = ny*nz, length nx ---
        k_thomas_axis<<< grid_for(ny*nz*g->nd, B), B >>>(
            g->d_soa, nv, ns, nx, ny*nz, g->d_denom_x, g->d_cx, g->d_c1, g->d_diff_subs, g->nd );

        // L0 (x,y,z) -> Ly (y,x,z): make y contiguous
        k_permute<<< grid_for(nv,B), B >>>( g->d_soa, g->d_tmp, nv, ns,
            nx,ny,nz, 0,1,2,   ny,nx,nz, 1,0,2 );
        // --- y-sweep on d_tmp: y contiguous. lines = nx*nz, length ny ---
        k_thomas_axis<<< grid_for(nx*nz*g->nd, B), B >>>(
            g->d_tmp, nv, ns, ny, nx*nz, g->d_denom_y, g->d_cy, g->d_c1, g->d_diff_subs, g->nd );
        // Ly (y,x,z) -> L0 (x,y,z)
        k_permute<<< grid_for(nv,B), B >>>( g->d_tmp, g->d_soa, nv, ns,
            ny,nx,nz, 1,0,2,   nx,ny,nz, 0,1,2 );

        // L0 (x,y,z) -> Lz (z,x,y): make z contiguous
        k_permute<<< grid_for(nv,B), B >>>( g->d_soa, g->d_tmp, nv, ns,
            nx,ny,nz, 0,1,2,   nz,nx,ny, 2,0,1 );
        // --- z-sweep on d_tmp: z contiguous. lines = nx*ny, length nz ---
        k_thomas_axis<<< grid_for(nx*ny*g->nd, B), B >>>(
            g->d_tmp, nv, ns, nz, nx*ny, g->d_denom_z, g->d_cz, g->d_c1, g->d_diff_subs, g->nd );
        // Lz (z,x,y) -> L0 (x,y,z)
        k_permute<<< grid_for(nv,B), B >>>( g->d_tmp, g->d_soa, nv, ns,
            nz,nx,ny, 2,0,1,   nx,ny,nz, 0,1,2 );
    }
    CUDA_CHECK( cudaGetLastError() );
}

void gpu_solve_3D_LOD(gpu_field* g)
{
    enqueue_3D_LOD(g);
    CUDA_CHECK( cudaDeviceSynchronize() );
}

bool gpu_backend_is_cuda() { return true; }

// =============================================================================
//  CPU FALLBACK  (no CUDA toolkit required)
// =============================================================================