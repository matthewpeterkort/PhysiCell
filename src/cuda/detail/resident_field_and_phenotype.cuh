// Private CUDA implementation detail. Included in the runtime translation unit.
static __device__ double& resident_rate_at(resident_view view, unsigned int slot, unsigned int column)
{
    return view.rates.values[static_cast<std::size_t>(column) * view.capacity + slot];
}

static __device__ double resident_secretion_rate(resident_view view, unsigned int slot, unsigned int substrate)
{
    const auto column = view.rates.columns[substrate];
    if (column >= 0)
        return resident_rate_at(view, slot, column);
    const auto& cell = view.cells[slot];
    return cell.death < 0 ? view.types[cell.type].secretion[substrate] : 0.0;
}

static __device__ double resident_death_rate(resident_view view, unsigned int slot, unsigned int model)
{
    const auto column = view.rates.columns[resident_max_substrates + model];
    return column >= 0 ? resident_rate_at(view, slot, column) :
        view.types[view.cells[slot].type].death_rates[model];
}

static __device__ void resident_set_rate(resident_view view, unsigned int slot, unsigned int index, double value)
{
    const auto column = view.rates.columns[index];
    if (column >= 0)
        resident_rate_at(view, slot, column) = value;
}

static __device__ void resident_copy_rates(resident_view view, unsigned int from, unsigned int to)
{
    for (unsigned int column = 0; column < view.rates.width; ++column)
        resident_rate_at(view, to, column) = resident_rate_at(view, from, column);
}

static __device__ void resident_store_rates(resident_view view, unsigned int slot,
                                            const double* secretion, const double* death)
{
    for (unsigned int s = 0; s < view.substrates_count; ++s)
        resident_set_rate(view, slot, s, secretion[s]);
    for (unsigned int d = 0; d < resident_death_models; ++d)
        resident_set_rate(view, slot, resident_max_substrates + d, death[d]);
}

static __global__ void resident_secretion(resident_view view,
                                           const unsigned int* offsets, const unsigned int* slots,
                                           double* density, unsigned int voxels, double dt, double voxel_volume)
{
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto voxel = thread / view.substrates_count;
    if (voxel >= voxels || offsets[voxel] == offsets[voxel + 1])
        return;
    const auto substrate = thread % view.substrates_count;
    auto& destination = density[substrate * voxels + voxel];
    double value = destination;
    for (auto index = offsets[voxel]; index < offsets[voxel + 1]; ++index)
    {
        const auto row = slots[index];
        const auto& cell = view.cells[row];
        const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
        const auto secretion = resident_secretion_rate(view, row, substrate);
        const auto uptake = cell.death < 0 ? rates.uptake : rates.uptake * 0.10;
        const auto weight = dt * cell.phenotype.total / voxel_volume;
        const auto source = ((0.0 + secretion) * rates.saturation) * weight;
        double denominator = 1.0 + weight * secretion;
        denominator += weight * uptake;
        const auto exported = cell.death < 0 ? (rates.export_rate * dt) * (1.0 / voxel_volume) : 0.0;
        value = (value + source) / denominator + exported;
    }
    destination = value;
}

static __device__ gpu_phenotype_input resident_phenotype_input(
    resident_view view, const resident_phenotype_state& state)
{
    const auto& rates = view.volume_profiles[state.volume_profile];
    const auto& integrity = view.integrity_profiles[state.integrity_profile];
    return {state.total, state.nuclear, state.fluid, state.nuclear_solid, state.cytoplasmic_solid,
        state.calcified, state.target_fluid, state.target_nuclear, state.target_ratio,
        rates.fluid, rates.nuclear, rates.cytoplasmic, rates.calcification,
        state.damage, integrity.damage, integrity.repair};
}

static __device__ void resident_enter(resident_cell_state& cell, const resident_type& type,
                                      resident_entry entry, double* cytoplasmic_target)
{
    auto& volume = cell.phenotype;
    if (entry == resident_entry::live)
    {
        volume.target_nuclear *= 2.0;
        if (cytoplasmic_target)
            *cytoplasmic_target *= 2.0;
        return;
    }
    if (entry == resident_entry::none)
        return;
    const auto& death = type.deaths[cell.death];
    const bool lysis = entry == resident_entry::lysis;
    volume.target_fluid = entry == resident_entry::necrosis ? 1.0 : 0.0;
    volume.target_nuclear = 0.0;
    if (cytoplasmic_target)
        *cytoplasmic_target = 0.0;
    if (!lysis)
        volume.target_ratio = 0.0;
    volume.volume_profile = lysis ? death.lysed_volume_profile : death.volume_profile;
    cell.rupture_volume = volume.total * (lysis ? 9e99 : death.relative_rupture);
}

static __device__ double* resident_custom(resident_view view, unsigned int slot)
{
    return view.custom_values + static_cast<std::size_t>(slot) * view.custom_width;
}

static __device__ void resident_change_type(resident_view view, unsigned int slot, unsigned int index)
{
    auto& cell = view.cells[slot];
    const auto& type = view.types[index];
    if (view.custom_width)
    {
        auto* values = resident_custom(view, slot);
        const auto* defaults = view.custom_defaults + static_cast<std::size_t>(index) * view.custom_width;
        for (unsigned int i = 0; i < view.custom_width; ++i)
            if (!view.conserved_custom[i])
                values[i] = defaults[i];
    }
    cell.type = index;
    cell.phase = type.live_phase;
    cell.elapsed = type.default_elapsed;
    cell.phenotype.target_fluid = type.transform_target_fluid;
    cell.phenotype.target_nuclear = type.transform_target_nuclear;
    cell.phenotype.target_ratio = type.transform_target_ratio;
    cell.phenotype.damage = type.damage;
    cell.phenotype.integrity_profile = type.integrity_profile;
    if (view.migration_speed)
        view.migration_speed[slot] = type.motility.speed;
    for (int axis = 0; axis < 3; ++axis)
    {
        cell.motility[axis] = 0.0;
        if (view.bias_direction)
            view.bias_direction[slot].axes[axis] = type.motility.bias_direction[axis];
    }
    resident_store_rates(view, slot, type.secretion, type.death_rates);
}

static __global__ void resident_phenotype(resident_view view, const double* density, unsigned int voxels,
                                         double dt, std::uint64_t epoch)
{
    const auto slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= view.control->count || view.control->exhausted || view.cells[slot].outside)
        return;
    auto& cell = view.cells[slot];
    if (view.transformations && cell.death < 0)
    {
        const auto first_rate = cell.type * view.types_count;
        const gpu_transformation_cell input{cell.id, first_rate, first_rate + view.types_count};
        const auto target = select_transformation(input, view.transformations, dt, view.seed, epoch);
        if (target >= 0)
        {
            resident_change_type(view, slot, target);
            if (view.attacks)
            {
                view.attacks[slot].target = gpu_no_contact;
                view.attacks[slot].delivered = 0.0;
            }
        }
    }
    const auto& type = view.types[cell.type];
    const auto voxel = view.locations[slot].diffusion_voxel;
    for (auto i = type.first_rule; voxel >= 0 && i < type.last_rule; ++i)
    {
        const auto& rule = view.rules[i];
        const gpu_rule_job job{static_cast<unsigned int>(voxel), i, cell.death >= 0};
        const auto result = evaluate_density_rule(density, voxels, view.signals, rule.rule, job);
        if (result < -9e90)
            continue;
        switch (rule.target)
        {
        case resident_behavior::migration_speed: view.migration_speed[slot] = result; break;
        case resident_behavior::death_rate: resident_set_rate(view, slot, resident_max_substrates + rule.index, result); break;
        case resident_behavior::secretion: resident_set_rate(view, slot, rule.index, result); break;
        }
    }

    auto& volume = cell.phenotype;
    const auto updated = update_phenotype_values(resident_phenotype_input(view, volume), dt);
    volume.total = updated.total;
    volume.nuclear = updated.nuclear;
    volume.fluid = updated.fluid;
    volume.nuclear_solid = updated.nuclear_solid;
    volume.cytoplasmic_solid = updated.cytoplasmic_solid;
    volume.calcified = updated.calcified;
    volume.damage = updated.damage;
    auto* cytoplasmic_target = view.cytoplasmic_target ? view.cytoplasmic_target + slot : nullptr;
    if (cytoplasmic_target)
        *cytoplasmic_target = updated.target_cytoplasmic;
    cell.radius = updated.radius;

    auto phase = view.phases[cell.phase].cycle;
    phase.elapsed = cell.elapsed;
    gpu_death_choice choices[resident_death_models];
    for (unsigned int i = 0; i < resident_death_models; ++i)
    {
        const auto& death = type.deaths[i];
        choices[i] = {resident_death_rate(view, slot, i), death.relative_rupture, view.phases[death.first_phase].cycle};
    }
    const gpu_lifecycle_cell input{volume.total, cell.rupture_volume, phase, cell.id,
        0, cell.death < 0 ? resident_death_models : 0};
    const auto result = evaluate_lifecycle(input, view.links, choices, dt, view.seed, epoch);
    if (result.death_model >= 0)
    {
        cell.death = result.death_model;
        cell.phase = type.deaths[cell.death].first_phase;
        for (auto& speed : cell.motility)
            speed = 0.0;
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            resident_set_rate(view, slot, s, 0.0);
        resident_enter(cell, type, view.phases[cell.phase].entry, cytoplasmic_target);
    }
    cell.elapsed = result.elapsed;
    if (result.destination >= 0)
    {
        const auto first = cell.death < 0 ? type.live_phase : type.deaths[cell.death].first_phase;
        cell.phase = first + result.destination;
        resident_enter(cell, type, view.phases[cell.phase].entry, cytoplasmic_target);
    }
    cell.divide = result.divide;
    cell.removal = result.remove ? 0 : gpu_no_contact;
    if (result.divide || result.remove)
        atomicExch(&view.control->population_events, 1u);
}
