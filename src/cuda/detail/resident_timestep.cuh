void gpu_resident_cells_step(gpu_resident_cells* population, double diffusion_dt, double phenotype_dt,
                             double mechanics_dt)
{
    auto& p = *population;
    auto& field = *p.field;
    enqueue_3D_LOD(&field);
    const auto blocks = resident_blocks(p.view.capacity);
    auto& diffusion = p.diffusion_index;
    if (p.diffusion_index_dirty)
    {
        resident_pack_diffusion_keys<<<blocks, resident_block>>>(
            p.view, field.p.nv, p.moved_slots, diffusion.slots[0]);
        CUDA_CHECK(cudaGetLastError());
        resident_build_index(p, diffusion, field.p.nv, blocks);
        p.diffusion_index_dirty = false;
    }
    const auto secretion_work = static_cast<std::size_t>(field.p.nv) * field.p.ns;
    resident_secretion<<<resident_blocks(secretion_work), resident_block>>>(
        p.view, diffusion.offsets.data, diffusion.sorted_slots, field.d_soa, field.p.nv, diffusion_dt, p.voxel_volume);
    CUDA_CHECK(cudaGetLastError());
    if (phenotype_dt > 0.0)
    {
        p.diffusion_index_dirty = true;
        ++p.phenotype_epoch;
        resident_phenotype<<<blocks, resident_block>>>(p.view, field.d_soa, field.p.nv, phenotype_dt, p.phenotype_epoch);
        CUDA_CHECK(cudaGetLastError());
        resident_commit_population<<<1, 32>>>(p.view, p.motion, p.phenotype_epoch, true, p.moved_slots);
        CUDA_CHECK(cudaGetLastError());
    }
    if (mechanics_dt > 0.0)
    {
        p.diffusion_index_dirty = true;
        auto motion = p.motion;
        if (p.mechanics_epoch++ == 0)
        {
            p.motion.current_scale = 1.5 * mechanics_dt;
            p.motion.previous_scale = -0.5 * mechanics_dt;
            motion = p.motion;
        }
        const resident_contact_geometry contacts{p.contact_locations.data, p.contact_members.data,
            p.contact_heads.data, p.contact_population.data, p.contact_ids.data, p.mechanics_voxels};
        const auto compact = !p.view.members;
        if (p.implicit_mechanics_bins)
            CUDA_CHECK(cudaMemsetAsync(p.compact_voxel_reach.data, 0, p.reach_tiles * sizeof(float)));
        resident_pack_mechanics<<<blocks, resident_block>>>(p.view, p.spatial_work ? nullptr : p.pairs.data,
            p.voxel_reach.data, p.compact_voxel_reach.data, motion.mechanics_grid, contacts,
            compact ? p.moved_slots : nullptr, p.mechanics_index.slots[0]);
        CUDA_CHECK(cudaGetLastError());
        if (p.implicit_mechanics_bins)
            CUDA_CHECK(cub::DeviceReduce::Max(p.select_scratch.data, p.maximum_extent_bytes, p.compact_voxel_reach.data,
                p.compact_maximum_extent.data, p.reach_tiles));
        else
            CUDA_CHECK(cub::DeviceReduce::Max(p.select_scratch.data, p.maximum_extent_bytes, p.voxel_reach.data,
                p.maximum_extent.data, p.mechanics_voxels));
        if (compact)
            resident_build_index(p, p.mechanics_index, p.mechanics_voxels, blocks);
        const resident_pair_view view{p.motion.mechanics_grid, p.pairs.data, p.locations.data, p.centers.data, p.voxel_reach.data,
            p.mechanics_index.offsets.data, p.mechanics_index.sorted_slots, p.neighbor_offsets.data, p.neighbors.data, p.affinities.data, nullptr,
            p.types_count, p.heads.data, p.members.data, p.maximum_extent.data, p.view.types, p.type_pair_strengths.data};
        const bool interactions = p.interaction_events.data != nullptr;
        if (interactions)
            CUDA_CHECK(cudaMemsetAsync(p.interaction_claims.data, 0xff,
                p.view.capacity * sizeof(unsigned long long)));
        const auto launch_mechanics = [&](auto implicit, const auto& geometry) {
            resident_mechanics<decltype(implicit)::value><<<blocks, resident_block>>>(
                p.view, geometry, p.velocities.data, p.contact_counts.data,
                field.d_soa, field.p.nx, field.p.ny, field.p.nz, field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch,
                p.interaction_events.data, p.interaction_claims.data, p.interaction_keys.data, motion);
        };
        if (p.spatial_work)
        {
            // Decide every window before any cell can move.
            if (p.slab_capacity)
                resident_preflight_slab_plan(p, resident_fine_pairs(p, p.sorted_positions));
            // The immutable pre-move geometry also backs contact snapshots.
            if (!p.slab_capacity)
            {
                resident_pack_sorted_geometry<<<blocks, resident_block>>>(p.view,
                    p.mechanics_index.sorted_slots, p.pairs.data, p.sorted_positions);
                CUDA_CHECK(cudaGetLastError());
                launch_mechanics(std::true_type{}, resident_fine_pairs(p, p.sorted_positions));
            }
            else
            {
                auto* next = p.sorted_positions;
                auto* previous = next + p.slab_capacity;
                static_assert(2 * sizeof(spatial_xyz) % alignof(resident_pair_cell) == 0);
                auto* pairs = reinterpret_cast<resident_pair_cell*>(previous + p.slab_capacity);
                unsigned int previous_first = 0;
                for (const auto slab : p.slab_plan)
                {
                    if (slab.end > slab.first)
                    {
                        resident_stage_slab<<<resident_blocks(slab.end - slab.first), resident_block>>>(
                            p.view, p.mechanics_index.sorted_slots, pairs, next, previous, slab, previous_first);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    if (slab.center_end > slab.center)
                    {
                        auto geometry = resident_fine_pairs(p, next);
                        geometry.cells = pairs;
                        resident_mechanics<true><<<resident_blocks(slab.center_end - slab.center), resident_block>>>(
                            p.view, geometry, nullptr, nullptr, field.d_soa, field.p.nx, field.p.ny, field.p.nz,
                            field.p.nv, p.spacing, mechanics_dt, p.mechanics_epoch, nullptr, nullptr, nullptr, motion, slab);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    previous_first = slab.first;
                    std::swap(next, previous);
                }
            }
        }
        else if (p.implicit_mechanics_bins)
            launch_mechanics(std::true_type{}, resident_fine_pairs(p, p.locations.data));
        else
            launch_mechanics(std::false_type{}, view);
        CUDA_CHECK(cudaGetLastError());
        if (p.automated_springs && p.view.spring_degree)
        {
            resident_propose_detachment<<<blocks, resident_block>>>(p.view, p.detachments.data, mechanics_dt, p.mechanics_epoch);
            CUDA_CHECK(cudaGetLastError());
            resident_commit_springs<<<1, 1>>>(p.view, view, p.detachments.data,
                mechanics_dt, p.mechanics_epoch);
            CUDA_CHECK(cudaGetLastError());
            resident_spring_forces<<<blocks, resident_block>>>(p.view, view, p.velocities.data);
            CUDA_CHECK(cudaGetLastError());
        }
        if (interactions)
        {
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(p.select_scratch.data, p.interaction_sort_bytes,
                p.interaction_keys.data, p.ordered_interaction_keys.data, p.view.capacity));
            if (p.interaction_select_bytes)
            {
                resident_apply_independent_interactions<<<blocks, resident_block>>>(p.view, p.ordered_interaction_keys.data,
                    p.interaction_claims.data, p.interaction_events.data, p.interaction_keys.data);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(select_interaction_removals(p, p.select_scratch.data));
            }
            else
            {
                resident_apply_interactions<<<1, 1>>>(p.view, p.ordered_interaction_keys.data,
                    p.interaction_claims.data, p.interaction_events.data, mechanics_dt, p.mechanics_epoch, p.moved_slots);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        if (!p.spatial_work)
        {
            resident_move<<<blocks, resident_block>>>(p.view, p.velocities.data, motion, p.automated_springs && p.view.spring_degree);
            CUDA_CHECK(cudaGetLastError());
        }
        if (interactions)
        {
            resident_commit_population<<<1, 32>>>(p.view, p.motion, p.mechanics_epoch, false, p.moved_slots,
                p.interaction_select_bytes ? p.moved_count.data : nullptr);
            CUDA_CHECK(cudaGetLastError());
        }
        if (p.view.members)
        {
            CUDA_CHECK(cub::DeviceSelect::If(p.select_scratch.data, p.select_bytes, thrust::make_counting_iterator(0u),
                p.moved_slots, p.moved_count.data, p.view.capacity, resident_moved_voxel{p.view}));
            resident_commit_moved_bins<<<1, 1>>>(p.view, p.moved_slots, p.moved_count.data);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

unsigned int gpu_resident_cells_count(gpu_resident_cells* population)
{
    resident_control state{};
    CUDA_CHECK(cudaMemcpy(&state, population->control.data, sizeof(state), cudaMemcpyDeviceToHost));
    if (state.exhausted)
        throw std::runtime_error("Resident CUDA slot or spring degree capacity exhausted");
    return state.count;
}

void gpu_resident_cells_snapshot(gpu_resident_cells* population, resident_snapshot& snapshot)
{
    auto& p = *population;
    const auto count = gpu_resident_cells_count(&p);
    snapshot.cells.resize(count);
    snapshot.locations.resize(count);
    if (count)
    {
        device_buffer<resident_cell> staging;
        staging.reserve(std::min(count, resident_transfer_rows), false);
        for (unsigned int offset = 0; offset < count; )
        {
            const auto rows = std::min(resident_transfer_rows, count - offset);
            resident_read_cells<<<resident_blocks(rows), resident_block>>>(p.view, staging.data, offset, rows);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(snapshot.cells.data() + offset, staging.data, rows * sizeof(resident_cell),
                cudaMemcpyDeviceToHost));
            offset += rows;
        }
    }
    p.locations.download(snapshot.locations);
    if (p.view.custom_width)
    {
        snapshot.custom_values.resize(static_cast<std::size_t>(count) * p.view.custom_width);
        p.custom_values.download(snapshot.custom_values);
    }
    if (p.attacks.data)
    {
        snapshot.attacks.resize(count);
        p.attacks.download(snapshot.attacks);
    }
    if (p.view.spring_degree)
    {
        std::vector<unsigned int> degrees(count);
        p.spring_counts.download(degrees);
        std::vector<unsigned int> targets(static_cast<std::size_t>(count) * p.view.spring_degree);
        p.spring_targets.download(targets);
        snapshot.spring_offsets.push_back(0);
        for (unsigned int slot = 0; slot < count; ++slot)
        {
            const auto start = targets.begin() + static_cast<std::size_t>(slot) * p.view.spring_degree;
            snapshot.springs.insert(snapshot.springs.end(), start, start + degrees[slot]);
            snapshot.spring_offsets.push_back(snapshot.springs.size());
        }
    }
    if (!count || !p.capture_contacts || p.mechanics_epoch == 0)
        return;

    // Pair inputs and contact counts hold the last mechanics pass. Rows may
    // have been appended or removed in a later phenotype-only step.
    std::vector<unsigned int> contact_count(1);
    p.contact_population.download(contact_count);
    const auto previous_count = contact_count.front();
    std::vector<unsigned int> counts(previous_count);
    p.contact_counts.download(counts);
    snapshot.contact_offsets.assign(previous_count + 1, 0);
    for (unsigned int row = 0; row < previous_count; ++row)
    {
        const auto end = static_cast<std::uint64_t>(snapshot.contact_offsets[row]) + counts[row];
        if (end > std::numeric_limits<unsigned int>::max())
            throw std::length_error("Too many contacts in resident CUDA snapshot");
        snapshot.contact_offsets[row + 1] = static_cast<unsigned int>(end);
    }
    snapshot.contacts.resize(snapshot.contact_offsets.back());
    if (snapshot.contacts.empty())
        return;
    auto& field = *p.field;
    const auto* offsets = field.pair_contact_offsets.upload(snapshot.contact_offsets);
    field.pair_contacts.reserve(snapshot.contacts.size());
    const resident_pair_view view{p.motion.mechanics_grid, p.pairs.data, p.contact_locations.data, p.centers.data,
        p.voxel_reach.data, p.mechanics_index.offsets.data, p.mechanics_index.sorted_slots, p.neighbor_offsets.data, p.neighbors.data, p.affinities.data, nullptr,
        p.types_count, p.contact_heads.data, p.contact_members.data, p.maximum_extent.data, p.view.types, p.type_pair_strengths.data};
    if (p.spatial_work)
        write_pair_contacts<true><<<resident_blocks(previous_count), resident_block>>>(resident_fine_pairs(p, p.sorted_positions),
            previous_count, offsets, field.pair_contacts.data);
    else if (p.implicit_mechanics_bins)
        write_pair_contacts<true><<<resident_blocks(previous_count), resident_block>>>(
            resident_fine_pairs(p, p.contact_locations.data), previous_count, offsets, field.pair_contacts.data);
    else
        write_pair_contacts<<<resident_blocks(previous_count), resident_block>>>(view,
            previous_count, offsets, field.pair_contacts.data);
    CUDA_CHECK(cudaGetLastError());
    snapshot.contact_ids.resize(previous_count);
    p.contact_ids.download(snapshot.contact_ids);
    field.pair_contacts.download(snapshot.contacts);
}
