#pragma once

namespace BioFVM
{
// Private CUDA implementation detail. Included in the runtime translation unit.
static void prepare_contact_offsets(gpu_pair_batch& batch)
{
    batch.contact_offsets.resize(batch.cells.size() + 1);
    batch.contact_offsets[0] = 0;
    for (std::size_t i = 0; i < batch.results.size(); ++i)
    {
        const auto total = static_cast<unsigned long long>(batch.contact_offsets[i]) + batch.results[i].contacts;
        if (total > 0xffffffffULL)
            throw std::length_error("Too many mechanics contacts for one CUDA batch");
        batch.contact_offsets[i + 1] = static_cast<unsigned int>(total);
    }
    batch.contact_cells.resize(batch.contact_offsets.back());
}

bool gpu_pair_batch::append_affinity_override(std::size_t slot, const std::vector<double>& cell_affinities)
{
    if (types == 0 || cell_affinities.size() < types || cells[slot].type < 0 ||
        static_cast<unsigned int>(cells[slot].type) >= types)
        return false;

    const auto offset = static_cast<std::size_t>(cells[slot].type) * types;
    if (std::memcmp(affinities.data() + offset, cell_affinities.data(), types * sizeof(double)) == 0)
        return true;
    const auto row = affinities.size() / types;
    if (row >= std::numeric_limits<unsigned int>::max())
        return false;
    if (affinity_overrides.empty())
        affinity_overrides.resize(cells.size(), 0);
    affinity_overrides[slot] = static_cast<unsigned int>(row) + 1;
    affinities.insert(affinities.end(), cell_affinities.begin(), cell_affinities.begin() + types);
    return true;
}
} // namespace BioFVM
