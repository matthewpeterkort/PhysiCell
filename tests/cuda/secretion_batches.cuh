#pragma once

namespace BioFVM
{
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

static void upload_secretion_rows(batch_field* g, const gpu_secretion_batch& batch,
                                  std::size_t first, std::size_t last, bool copy_export)
{
    const auto offset = first * g->p.ns;
    const auto bytes = (last - first) * g->p.ns * sizeof(double);
    CUDA_CHECK(cudaMemcpy(g->secretion_source.data() + offset, batch.temp1.data() + offset, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->secretion_denominator.data() + offset, batch.temp2.data() + offset, bytes, cudaMemcpyHostToDevice));
    g->batches.secretion_bytes += 2 * bytes;
    if (copy_export)
    {
        CUDA_CHECK(cudaMemcpy(g->secretion_export.data() + offset, batch.temp_export2.data() + offset, bytes, cudaMemcpyHostToDevice));
        g->batches.secretion_bytes += bytes;
    }
}

void gpu_apply_secretion(batch_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion)
{
    if (!batch.has_export)
        g->secretion_export = {};
    if (batch.keys.empty())
    {
        g->secretion_uploaded = false;
        return;
    }
    const auto ns = g->p.ns;
    const auto rows = static_cast<unsigned int>(batch.keys.size());
    if (rows > g->secretion_keys.capacity())
    {
        g->secretion_uploaded = false;
        g->secretion_export = {};
        const auto elements = static_cast<std::size_t>(rows) * ns;
        g->secretion_keys.reserve(rows);
        g->secretion_source.reserve(elements);
        g->secretion_denominator.reserve(elements);
    }
    const bool new_export_column = batch.has_export && !g->secretion_export.data();
    if (new_export_column)
    {
        g->secretion_export.reserve(g->secretion_keys.capacity() * ns);
        const auto bytes = batch.temp_export2.size() * sizeof(double);
        CUDA_CHECK(cudaMemcpy(g->secretion_export.data(), batch.temp_export2.data(), bytes, cudaMemcpyHostToDevice));
        g->batches.secretion_bytes += bytes;
    }
    const bool copy_export_rows = batch.has_export && !new_export_column;
    auto& layout = g->sec_layout;
    const auto update = prepare_secretion_layout(layout, batch, layout_changed, !g->secretion_uploaded, g->batches);
    constexpr unsigned int block = 128;
    if (update == secretion_layout_update::rebuild)
    {
        if (motion_keys_match(g->pair_motion_owner, g->pair_motion_epoch, motion, batch.keys))
        {
            build_motion_secretion_keys<<<(batch.keys.size() + block - 1) / block, block>>>(
                g->cell_locations.data(), g->secretion_keys.data(), batch.keys.size());
            CUDA_CHECK(cudaGetLastError());
            ++g->batches.secretion_motion_rebuilds;
        }
        else
        {
            const auto key_bytes = batch.keys.size() * sizeof(std::uint64_t);
            CUDA_CHECK(cudaMemcpy(g->secretion_keys.data(), batch.keys.data(), key_bytes, cudaMemcpyHostToDevice));
            g->batches.secretion_bytes += key_bytes;
        }
        const auto begin = thrust::device_pointer_cast(g->secretion_keys.data());
        thrust::sort(begin, begin + rows);
        g->sec_mask_initialized = false;
    }
    else if (update == secretion_layout_update::patch)
    {
        if (!g->sec_mask_initialized)
        {
            const auto words = (layout.base_rows + 31) / 32;
            g->sec_mask.reserve(words);
            CUDA_CHECK(cudaMemsetAsync(g->sec_mask.data(), 0, words * sizeof(unsigned int)));
            g->sec_mask_initialized = true;
        }
        const auto count = layout.changed_voxels.size();
        const auto* changed = g->sec_changed_voxels.upload(layout.changed_voxels);
        g->sec_replacement.upload(layout.replacement_keys);
        k_mask_secretion_voxels<<<(count + block - 1) / block, block>>>(g->secretion_keys.data(),
            layout.base_rows, changed, count, g->sec_mask.data());
        CUDA_CHECK(cudaGetLastError());
        g->batches.secretion_bytes += count * sizeof(unsigned int) +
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
    k_secretion<<<(work + block - 1) / block, block>>>(g->concentrations.data(), g->p.nv, ns,
        g->secretion_keys.data(), layout.base_rows, g->sec_replacement.data(), replacement_rows,
        g->sec_mask_initialized ? g->sec_mask.data() : nullptr, g->secretion_source.data(), g->secretion_denominator.data(), g->secretion_export.data());
    CUDA_CHECK(cudaGetLastError());
}
} // namespace BioFVM
