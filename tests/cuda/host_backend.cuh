#pragma once

namespace BioFVM
{
// Serial component adapters for host-only kernel checks.
struct batch_field
{
    batch_telemetry batches;
    gpu_telemetry telemetry;
    gpu_solver_params p;
    std::vector<real> soa;   // length nv*ns, SoA [s*nv+v]
    std::vector<real> gradient_snapshot;
    std::vector<real> c1, denom_x, cx, denom_y, cy, denom_z, cz, nodiff_decay;
    std::vector<std::uint64_t> secretion_keys;
    secretion_layout sec_layout;
    const gpu_pair_batch* pair_motion_owner = nullptr;
    std::size_t pair_motion_epoch = 0;
};

batch_field* batch_field_alloc( const gpu_solver_params& params )
{
    auto g = std::make_unique<batch_field>();
    g->p = params;
    g->soa.assign( (size_t)params.nv * params.ns, 0.0 );
    const auto pack = [](const std::vector<double>& values) {
        std::vector<real> packed(values.size());
        std::transform(values.begin(), values.end(), packed.begin(), [](double value) { return static_cast<real>(value); });
        return packed;
    };
    g->c1 = pack(params.c1);
    g->denom_x = pack(params.denom_x);
    g->cx = pack(params.cx);
    g->denom_y = pack(params.denom_y);
    g->cy = pack(params.cy);
    g->denom_z = pack(params.denom_z);
    g->cz = pack(params.cz);
    g->nodiff_decay = pack(params.nodiff_decay);
    return g.release();
}
void batch_field_free( batch_field* g ) { delete g; }

void batch_fill_field(batch_field* g, const std::vector<double>& values)
{
    if (values.size() != g->p.ns)
        throw std::invalid_argument("Initial field needs one value per substrate");
    for (unsigned int substrate = 0; substrate < g->p.ns; ++substrate)
        std::fill_n(g->soa.data() + static_cast<std::size_t>(substrate) * g->p.nv,
                    g->p.nv, static_cast<real>(values[substrate]));
}

void batch_upload( batch_field* g, const double* host_soa )
{
    const size_t bytes = g->soa.size() * sizeof(real);
    std::transform(host_soa, host_soa + g->soa.size(), g->soa.begin(),
                   [](double value) { return static_cast<real>(value); });
    g->telemetry.uploads++; g->telemetry.field_bytes += bytes;
}
void batch_download( batch_field* g, double* host_soa )
{
    const size_t bytes = g->soa.size() * sizeof(real);
    std::transform(g->soa.begin(), g->soa.end(), host_soa,
                   [](real value) { return static_cast<double>(value); });
    g->telemetry.downloads++; g->telemetry.field_bytes += bytes;
}
void gpu_capture_gradients(batch_field* g, gpu_gradient_spacing spacing,
                           const std::vector<unsigned int>& voxels, std::vector<real>& values)
{
    g->gradient_snapshot = g->soa;
    const auto ns = g->p.ns;
    values.resize(3 * voxels.size() * ns);
    for (std::size_t i = 0; i < voxels.size(); ++i)
        for (unsigned int s = 0; s < ns; ++s)
            sample_gradient(g->gradient_snapshot.data(), g->p.nx, g->p.ny, g->p.nz,
                            g->p.nv, voxels[i], s, spacing, values.data() + 3 * (i * ns + s));
}

void gpu_download_gradient_snapshot(batch_field* g, real* host_soa)
{
    std::memcpy(host_soa, g->gradient_snapshot.data(), g->gradient_snapshot.size() * sizeof(real));
}

void gpu_update_phenotype(batch_field*, real dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results)
{
    results.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        results[i] = update_phenotype_values(inputs[i], dt);
}

void gpu_compute_division_displacements(batch_field*, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results)
{
    results.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        results[i] = compute_division_displacement(inputs[i], seed, step);
}

void gpu_evaluate_transformations(batch_field*, real dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch)
{
    batch.targets.resize(batch.cells.size());
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        batch.targets[i] = select_transformation(batch.cells[i], batch.rates.data(), dt, seed, step);
}

void gpu_evaluate_lifecycle(batch_field*, real dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch)
{
    batch.results.resize(batch.cells.size());
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        batch.results[i] = evaluate_lifecycle(batch.cells[i], batch.links.data(), batch.deaths.data(), dt, seed, step);
}

void gpu_evaluate_rules(batch_field* g, gpu_rule_batch& batch)
{
    batch.values.resize(batch.jobs.size());
    for (std::size_t i = 0; i < batch.jobs.size(); ++i)
    {
        const auto& job = batch.jobs[i];
        batch.values[i] = evaluate_density_rule(g->soa.data(), g->p.nv, batch.signals.data(),
                                                 batch.rules[job.rule], job);
    }
}

void gpu_compute_pair_forces(batch_field* g, gpu_pair_batch& batch)
{
    g->pair_motion_owner = nullptr;
    batch.velocity_includes_motility = false;
    if (batch.cells.empty())
    {
        batch.results.clear();
        prepare_contact_offsets(batch);
        return;
    }
    const pair_view view{batch.domain, batch.cells.data(), batch.positions.data(),
                         batch.topology->centers.data(), batch.voxel_reach.data(),
                         batch.membership->offsets.data(), batch.membership->cells.data(),
                         batch.topology->offsets.data(), batch.topology->voxels.data(),
                         batch.affinities.data(), batch.affinity_overrides.empty() ? nullptr : batch.affinity_overrides.data(),
                         batch.types};
    batch.results.resize(batch.cells.size());
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        visit_pairs<false>(view, i, batch.results[i], nullptr);
    prepare_contact_offsets(batch);
    for (std::size_t i = 0; i < batch.cells.size(); ++i)
        if (batch.contact_offsets[i] != batch.contact_offsets[i + 1])
            visit_pairs<true>(view, i, batch.results[i], batch.contact_cells.data() + batch.contact_offsets[i]);
}

void gpu_resolve_interactions(batch_field*, const gpu_pair_batch& pairs, gpu_interaction_batch& batch,
                              real dt, unsigned int seed, std::uint64_t step)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    std::vector<unsigned long long> claims(count, ~0ULL);
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto result = propose_interactions(i, batch.cells.data(), batch.rates.data(), batch.types,
            pairs.contact_cells.empty() ? nullptr : pairs.contact_offsets.data(), pairs.contact_cells.data(), dt, seed, step);
        batch.results[i] = result;
        const auto id = batch.cells[i].id;
        if (result.ingest != gpu_no_contact)
            claims[result.ingest] = std::min<unsigned long long>(claims[result.ingest], id);
        if (result.fuse != gpu_no_contact)
            claims[result.fuse] = std::min<unsigned long long>(claims[result.fuse], id);
    }
    for (std::size_t i = 0; i < count; ++i)
        filter_interaction_claims(batch.results[i], batch.cells[i].id, claims.data());
}

void gpu_propose_attachments(batch_field*, const gpu_pair_batch& pairs, gpu_attachment_batch& springs,
                             real dt, unsigned int seed, std::uint64_t step)
{
    springs.attach.resize(pairs.contact_cells.size());
    springs.detach.resize(springs.targets.size());
    pair_view view{};
    view.cells = pairs.cells.data();
    view.affinities = pairs.affinities.data();
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : pairs.affinity_overrides.data();
    view.types = pairs.types;
    for (std::size_t i = 0; i < pairs.cells.size(); ++i)
        propose_attachments(view, i, springs.rates.data(), springs.offsets.data(),
                            pairs.contact_cells.empty() ? nullptr : pairs.contact_offsets.data(),
                            pairs.contact_cells.data(), springs.attach.data(), springs.detach.data(), dt, seed, step);
}

void gpu_apply_pair_springs(batch_field*, gpu_pair_batch& pairs, gpu_spring_batch& springs)
{
    if (pairs.cells.empty() || springs.targets.empty())
        return;
    pair_view view{};
    view.cells = pairs.cells.data();
    view.positions = pairs.positions.data();
    view.affinities = pairs.affinities.data();
    view.affinity_overrides = pairs.affinity_overrides.empty() ? nullptr : pairs.affinity_overrides.data();
    view.types = pairs.types;
    springs.velocities.resize(pairs.cells.size());
    for (std::size_t i = 0; i < pairs.cells.size(); ++i)
        springs.velocities[i] = apply_pair_springs(view, i, pairs.results[i], pairs.motion_inputs[i],
                                                   springs.elasticity.data(), springs.offsets.data(), springs.targets.data());
    pairs.velocity_includes_motility = true;
}

void gpu_integrate_pair_motion(batch_field* g, const gpu_motion_step& step, gpu_pair_batch& batch)
{
    batch.motion_outputs.resize(batch.motion_inputs.size());
    for (std::size_t i = 0; i < batch.motion_inputs.size(); ++i)
        batch.motion_outputs[i] = integrate_pair_motion(step, batch.cells[i], batch.positions[i], batch.results[i],
                                                          batch.motion_inputs[i], batch.velocity_includes_motility);
    g->pair_motion_owner = &batch;
    batch.motion_epoch = ++g->pair_motion_epoch;
}

void gpu_integrate_motion(batch_field*, const gpu_motion_step& step, std::vector<gpu_motion_row>& rows)
{
    for (auto& row : rows)
        integrate_motion(step, row);
}

void gpu_compute_motility(batch_field* g, gpu_gradient_spacing spacing,
                          const std::vector<gpu_motility_input>& inputs,
                          const std::vector<real>& weights,
                          std::vector<gpu_motility_output>& results, gpu_motility_random random)
{
    results.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        compute_motility(g->gradient_snapshot.data(), g->p.nx, g->p.ny, g->p.nz, g->p.nv,
                         spacing, inputs[i], weights.data(), results[i], random);
}

void gpu_apply_secretion(batch_field* g, const gpu_secretion_batch& batch, bool layout_changed,
                         const gpu_pair_batch* motion)
{
    auto& layout = g->sec_layout;
    if (batch.keys.empty())
    {
        layout.base_rows = 0;
        return;
    }
    if (prepare_secretion_layout(layout, batch, layout_changed, layout.base_rows == 0, g->batches) ==
        secretion_layout_update::rebuild)
    {
        if (motion_keys_match(g->pair_motion_owner, g->pair_motion_epoch, motion, batch.keys))
        {
            g->secretion_keys.resize(batch.keys.size());
            for (std::size_t row = 0; row < batch.keys.size(); ++row)
                g->secretion_keys[row] = gpu_secretion_key(static_cast<unsigned int>(motion->motion_outputs[row].diffusion_voxel),
                                                            static_cast<unsigned int>(row));
            ++g->batches.secretion_motion_rebuilds;
        }
        else
            g->secretion_keys = batch.keys;
        std::sort(g->secretion_keys.begin(), g->secretion_keys.end());
    }
    const auto ns = g->p.ns;
    const auto nv = g->p.nv;
    const auto apply = [&](std::uint64_t key) {
        const auto voxel = static_cast<unsigned int>(key >> 32);
        const auto row = static_cast<unsigned int>(key);
        for (unsigned int substrate = 0; substrate < ns; ++substrate)
        {
            auto& value = g->soa[static_cast<std::size_t>(substrate) * nv + voxel];
            const auto index = static_cast<std::size_t>(row) * ns + substrate;
            value = (value + batch.temp1[index]) / batch.temp2[index] +
                    (batch.has_export ? batch.temp_export2[index] : 0.0);
        }
    };
    const auto& overridden = layout.overridden_voxels;
    for (const auto key : g->secretion_keys)
        if (!std::binary_search(overridden.begin(), overridden.end(), static_cast<unsigned int>(key >> 32)))
            apply(key);
    for (const auto key : layout.replacement_keys)
        apply(key);
}

void batch_solve_3D_LOD( batch_field* g )
{
    const gpu_solver_params& P = g->p;
    const unsigned int nx=P.nx, ny=P.ny, nz=P.nz, ns=P.ns, nv=P.nv;
    const int ijump = 1;
    const int jjump = (int)nx;
    const int kjump = (int)nx*(int)ny;
    real* __restrict__ soa = g->soa.data();

    const real* __restrict__ c1 = g->c1.data();
    const real* __restrict__ dx = g->denom_x.data();
    const real* __restrict__ cxf= g->cx.data();
    const real* __restrict__ dy = g->denom_y.data();
    const real* __restrict__ cyf= g->cy.data();
    const real* __restrict__ dz = g->denom_z.data();
    const real* __restrict__ czf= g->cz.data();
    const unsigned int nd = P.diff_subs.size();
    const unsigned int nn = P.nodiff_subs.size();
    const unsigned int* diff = P.diff_subs.data();

    // scalar decay for non-diffusing substrates
    if( nn > 0 )
    {
        for( unsigned int v=0; v<nv; ++v )
            for( unsigned int si=0; si<nn; ++si )
                soa[ P.nodiff_subs[si]*nv + v ] *= g->nodiff_decay[si];
    }

    if( nd == 0 ) return;

    // x-sweep
    for( unsigned int k=0;k<nz;++k) for( unsigned int j=0;j<ny;++j)
    {
        const int n0 = (int)(0 + j*jjump + k*kjump);
        for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si]; soa[s*nv+n0] /= dx[s]; }
        for( unsigned int i=1;i<nx;++i){ const int n=n0+(int)i*ijump,nm=n-ijump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]+=c1[s]*soa[s*nv+nm]; soa[s*nv+n]/=dx[i*ns+s]; } }
        for( int i=(int)nx-2;i>=0;--i){ const int n=n0+i*ijump,np=n+ijump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]-=cxf[i*ns+s]*soa[s*nv+np]; } }
    }
    // y-sweep
    for( unsigned int k=0;k<nz;++k) for( unsigned int i=0;i<nx;++i)
    {
        const int n0 = (int)(i + 0*jjump + k*kjump);
        for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si]; soa[s*nv+n0] /= dy[s]; }
        for( unsigned int j=1;j<ny;++j){ const int n=n0+(int)j*jjump,nm=n-jjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]+=c1[s]*soa[s*nv+nm]; soa[s*nv+n]/=dy[j*ns+s]; } }
        for( int j=(int)ny-2;j>=0;--j){ const int n=n0+j*jjump,np=n+jjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]-=cyf[j*ns+s]*soa[s*nv+np]; } }
    }
    // z-sweep
    for( unsigned int j=0;j<ny;++j) for( unsigned int i=0;i<nx;++i)
    {
        const int n0 = (int)(i + j*jjump + 0*kjump);
        for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si]; soa[s*nv+n0] /= dz[s]; }
        for( unsigned int kk=1;kk<nz;++kk){ const int n=n0+(int)kk*kjump,nm=n-kjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]+=c1[s]*soa[s*nv+nm]; soa[s*nv+n]/=dz[kk*ns+s]; } }
        for( int kk=(int)nz-2;kk>=0;--kk){ const int n=n0+kk*kjump,np=n+kjump;
            for( unsigned int si=0; si<nd; ++si ){ unsigned int s=diff[si];
                soa[s*nv+n]-=czf[kk*ns+s]*soa[s*nv+np]; } }
    }
}

bool gpu_backend_is_cuda() { return false; }

const gpu_telemetry& batch_field_telemetry(const batch_field* g)
{
    static const gpu_telemetry empty;
    return g ? g->telemetry : empty;
}
} // namespace BioFVM
