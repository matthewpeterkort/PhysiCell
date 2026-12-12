// Private CUDA implementation detail. Included in the runtime translation unit.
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
