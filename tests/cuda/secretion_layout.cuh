#pragma once

namespace BioFVM
{
// Private CUDA implementation detail. Included in the runtime translation unit.
struct secretion_layout
{
    std::size_t base_rows = 0;
    std::vector<unsigned int> overridden_voxels;
    std::vector<unsigned int> changed_voxels;
    std::vector<std::uint64_t> replacement_keys;
};

enum class secretion_layout_update { reuse, rebuild, patch };

static secretion_layout_update prepare_secretion_layout(secretion_layout& layout,
    const gpu_secretion_batch& batch, bool layout_changed, bool force_rebuild,
    batch_telemetry& telemetry)
{
    if (!layout_changed && !force_rebuild)
        return secretion_layout_update::reuse;

    const auto rebuild = [&] {
        layout.base_rows = batch.keys.size();
        layout.overridden_voxels.clear();
        layout.changed_voxels.clear();
        layout.replacement_keys.clear();
        ++telemetry.secretion_rebuilds;
        return secretion_layout_update::rebuild;
    };
    if (force_rebuild || batch.rebuild_layout || batch.changed_voxels.empty())
        return rebuild();

    const auto limit = gpu_secretion_patch_limit(batch.keys.size());
    auto& changed = layout.changed_voxels;
    changed = batch.changed_voxels;
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    const auto& previous = layout.overridden_voxels;
    std::vector<unsigned int> overridden;
    overridden.reserve(changed.size() + previous.size());
    std::set_union(changed.begin(), changed.end(), previous.begin(), previous.end(),
                   std::back_inserter(overridden));
    if (overridden.size() > limit)
        return rebuild();

    auto& replacement = layout.replacement_keys;
    replacement.clear();
    for (const auto key : batch.keys)
    {
        const auto voxel = static_cast<unsigned int>(key >> 32);
        if (!std::binary_search(overridden.begin(), overridden.end(), voxel))
            continue;
        if (replacement.size() == limit)
            return rebuild();
        replacement.push_back(key);
    }
    std::sort(replacement.begin(), replacement.end());
    layout.overridden_voxels.swap(overridden);
    ++telemetry.secretion_patches;
    return secretion_layout_update::patch;
}

static bool motion_keys_match(const gpu_pair_batch* owner, std::size_t epoch,
                              const gpu_pair_batch* motion, const std::vector<std::uint64_t>& keys)
{
    if (!motion || motion != owner || motion->motion_epoch != epoch || motion->motion_outputs.size() < keys.size())
        return false;
    // A dense secretion row can reuse the device voxel only when it matches the
    // host's final placement and eligibility order after events and compaction.
    for (std::size_t row = 0; row < keys.size(); ++row)
    {
        const auto voxel = motion->motion_outputs[row].diffusion_voxel;
        if (voxel < 0 || keys[row] != gpu_secretion_key(static_cast<unsigned int>(voxel), static_cast<unsigned int>(row)))
            return false;
    }
    return true;
}
} // namespace BioFVM
