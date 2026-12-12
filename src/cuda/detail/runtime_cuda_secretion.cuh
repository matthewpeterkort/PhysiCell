// Private CUDA implementation detail. Included in the runtime translation unit.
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
