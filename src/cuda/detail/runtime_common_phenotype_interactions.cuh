// Private CUDA implementation detail. Included in the runtime translation unit.
static int select_transformation(const gpu_transformation_cell& cell, const double* rates,
                                 double dt, unsigned int seed, std::uint64_t step)
{
    for (auto rate = cell.first_rate; rate < cell.end_rate; ++rate)
    {
        const auto type = rate - cell.first_rate;
        if (cell_random(seed, step, cell.id, 8, type) <= rates[rate] * dt)
            return static_cast<int>(type);
    }
    return -1;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_lifecycle_result evaluate_lifecycle(const gpu_lifecycle_cell& cell, const gpu_cycle_link* links,
                                               const gpu_death_choice* deaths, double dt, unsigned int seed,
                                               std::uint64_t step)
{
    auto phase = cell.current_phase;
    auto rupture = cell.rupture_volume;
    gpu_lifecycle_result result{0.0, -1, -1, false, false};
    for (auto i = cell.first_death; i < cell.end_death; ++i)
    {
        const auto model = i - cell.first_death;
        if (cell_random(seed, step, cell.id, 2, model) < deaths[i].rate * dt)
        {
            result.death_model = static_cast<int>(model);
            phase = deaths[i].initial_phase;
            rupture = cell.total_volume * deaths[i].relative_rupture;
            break;
        }
    }
    result.elapsed = phase.elapsed + dt;
    for (auto i = phase.first_link; i < phase.end_link; ++i)
    {
        const auto& link = links[i];
        if (link.waits_for_rupture && cell.total_volume < rupture)
            continue;
        const auto transition = link.fixed_duration
            ? result.elapsed > (1.0 / link.rate) - 0.5 * dt
            : cell_random(seed, step, cell.id, 3, i - phase.first_link) < link.rate * dt;
        if (!transition)
            continue;
        result.divide = phase.divide;
        result.remove = phase.remove;
        if (!result.remove)
        {
            result.destination = link.destination;
            result.elapsed = 0.0;
        }
        break;
    }
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static gpu_interaction_result propose_interactions(unsigned int slot, const gpu_interaction_cell* cells,
                                                   const gpu_interaction_rates* rates, unsigned int types,
                                                   const unsigned int* offsets, const unsigned int* contacts,
                                                   double dt, unsigned int seed, std::uint64_t step)
{
    const auto& actor = cells[slot];
    gpu_interaction_result result{gpu_no_contact, gpu_no_contact, gpu_no_contact, false};
    if (!actor.eligible || actor.death != gpu_contact_death::live)
        return result;
    result.attack = actor.attack_target;
    const auto first = offsets ? offsets[slot] : 0;
    const auto end = offsets ? offsets[slot + 1] : 0;
    for (auto edge = first; edge < end; ++edge)
    {
        const auto target_slot = contacts[edge];
        const auto& target = cells[target_slot];
        if (target.volume < 1e-15)
            break;
        const auto draw = edge - first;
        const auto& rate = rates[static_cast<std::size_t>(slot) * types + target.type];
        auto phagocytosis = rate.phagocytosis;
        if (target.death == gpu_contact_death::apoptotic)
            phagocytosis = actor.apoptotic_phagocytosis;
        else if (target.death == gpu_contact_death::necrotic)
            phagocytosis = actor.necrotic_phagocytosis;
        else if (target.death == gpu_contact_death::other)
            phagocytosis = actor.other_phagocytosis;
        if (result.ingest == gpu_no_contact && cell_random(seed, step, actor.id, 4, draw) < phagocytosis * dt)
            result.ingest = target_slot;
        if (target.death != gpu_contact_death::live)
            continue;

        const auto immunogenicity = rates[static_cast<std::size_t>(target_slot) * types + actor.type].immunogenicity;
        if (result.attack == gpu_no_contact &&
            cell_random(seed, step, actor.id, 5, draw) < rate.attack * immunogenicity * dt)
            result.attack = target_slot;
        if (result.fuse == gpu_no_contact && cell_random(seed, step, actor.id, 6, draw) < rate.fusion * dt)
            result.fuse = target_slot;
    }
    if (result.attack != gpu_no_contact)
        result.stop_attack = cells[result.attack].death != gpu_contact_death::live ||
            cell_random(seed, step, actor.id, 7, 0) < dt / (1e-15 + actor.attack_duration);
    return result;
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static unsigned long long claim_key(unsigned int id, bool fusion)
{
    return 2ULL * id + static_cast<unsigned int>(fusion);
}

#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)
__host__ __device__
#endif
static void filter_interaction_claims(gpu_interaction_result& result, unsigned int id,
                                       const unsigned long long* claimed)
{
    if (result.ingest != gpu_no_contact && claimed[result.ingest] != claim_key(id, false))
        result.ingest = gpu_no_contact;
    if (result.fuse != gpu_no_contact && claimed[result.fuse] != claim_key(id, true))
        result.fuse = gpu_no_contact;
}
