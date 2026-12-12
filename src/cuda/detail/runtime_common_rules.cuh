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

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static double evaluate_density_rule(const double* density, unsigned int voxels,
                                    const gpu_rule_signal* signals, const gpu_rule& rule,
                                    const gpu_rule_job& job)
{
    double up = 0.0, down = 0.0;
    bool applies = false;
    for (auto i = rule.first_signal; i < rule.end_signal; ++i)
    {
        const auto& input = signals[i];
        const bool use_signal = !job.dead || input.applies_to_dead;
        const auto offset = static_cast<std::size_t>(input.substrate) * voxels + job.voxel;
        const double signal = use_signal ? density[offset] / input.scale : 0.0;
        const double term = pow(signal / input.half, input.power);
        if (input.increases)
            up += term;
        else
            down += term;
        applies |= use_signal;
    }
    if (!applies)
        return -9e99;
    const double raised = rule.base + (rule.maximum - rule.base) * (up / (1.0 + up));
    return raised + (rule.minimum - raised) * (down / (1.0 + down));
}
