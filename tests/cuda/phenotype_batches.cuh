#pragma once

namespace BioFVM
{
// Private CUDA implementation detail. Included in the runtime translation unit.
static __global__ void gather_gradients(const double* field, unsigned int nx, unsigned int ny,
                                        unsigned int nz, unsigned int nv, unsigned int ns,
                                        const unsigned int* voxels, std::size_t count,
                                        gpu_gradient_spacing spacing, double* values)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    sample_gradient(field, nx, ny, nz, nv, voxels[i / ns], i % ns, spacing, values + 3 * i);
}

static __global__ void update_phenotype_rows(const gpu_phenotype_input* inputs, gpu_phenotype_output* results,
                                              std::size_t count, double dt)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = update_phenotype_values(inputs[i], dt);
}

void gpu_update_phenotype(batch_field* g, double dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->phenotype_inputs.upload(inputs);
    g->phenotype_results.reserve(count);
    constexpr unsigned int threads = 128;
    update_phenotype_rows<<<(count + threads - 1) / threads, threads>>>(rows, g->phenotype_results.data(), count, dt);
    CUDA_CHECK(cudaGetLastError());
    g->phenotype_results.download(results);
    g->batches.phenotype_bytes += count * (sizeof(gpu_phenotype_input) + sizeof(gpu_phenotype_output));
}

static __global__ void compute_division_rows(const gpu_division_input* inputs, gpu_division_output* results,
                                              std::size_t count, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = compute_division_displacement(inputs[i], seed, step);
}

void gpu_compute_division_displacements(batch_field* g, unsigned int seed, std::uint64_t step,
                                         const std::vector<gpu_division_input>& inputs,
                                         std::vector<gpu_division_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->division_inputs.upload(inputs);
    g->division_results.reserve(count);
    constexpr unsigned int threads = 128;
    compute_division_rows<<<(count + threads - 1) / threads, threads>>>(
        rows, g->division_results.data(), count, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->division_results.download(results);
    g->batches.lifecycle_bytes += count * (sizeof(gpu_division_input) + sizeof(gpu_division_output));
}

static __global__ void select_transformation_rows(const gpu_transformation_cell* cells, const double* rates,
                                                   int* targets, std::size_t count, double dt,
                                                   unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        targets[i] = select_transformation(cells[i], rates, dt, seed, step);
}

void gpu_evaluate_transformations(batch_field* g, double dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch)
{
    const auto count = batch.cells.size();
    batch.targets.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->transformation_cells.upload(batch.cells);
    const auto* rates = g->transformation_rates.upload(batch.rates);
    g->transformation_targets.reserve(count);
    constexpr unsigned int threads = 128;
    select_transformation_rows<<<(count + threads - 1) / threads, threads>>>(
        cells, rates, g->transformation_targets.data(), count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->transformation_targets.download(batch.targets);
    g->batches.lifecycle_bytes += count * (sizeof(gpu_transformation_cell) + sizeof(int)) + batch.rates.size() * sizeof(double);
}

static __global__ void evaluate_lifecycle_rows(const gpu_lifecycle_cell* cells, const gpu_cycle_link* links,
                                                const gpu_death_choice* deaths, gpu_lifecycle_result* results,
                                                std::size_t count, double dt, unsigned int seed, std::uint64_t step)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        results[i] = evaluate_lifecycle(cells[i], links, deaths, dt, seed, step);
}

void gpu_evaluate_lifecycle(batch_field* g, double dt, unsigned int seed, std::uint64_t step,
                            gpu_lifecycle_batch& batch)
{
    const auto count = batch.cells.size();
    batch.results.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->lifecycle_cells.upload(batch.cells);
    const auto* links = g->lifecycle_links.upload(batch.links);
    const auto* deaths = g->lifecycle_deaths.upload(batch.deaths);
    g->lifecycle_results.reserve(count);
    constexpr unsigned int threads = 128;
    evaluate_lifecycle_rows<<<(count + threads - 1) / threads, threads>>>(
        cells, links, deaths, g->lifecycle_results.data(), count, dt, seed, step);
    CUDA_CHECK(cudaGetLastError());
    g->lifecycle_results.download(batch.results);
    g->batches.lifecycle_bytes += count * (sizeof(gpu_lifecycle_cell) + sizeof(gpu_lifecycle_result)) +
        batch.links.size() * sizeof(gpu_cycle_link) + batch.deaths.size() * sizeof(gpu_death_choice);
}

static __global__ void evaluate_rule_jobs(const double* density, unsigned int voxels,
                                           const gpu_rule_signal* signals, const gpu_rule* rules,
                                           const gpu_rule_job* jobs, double* values, std::size_t count)
{
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = evaluate_density_rule(density, voxels, signals, rules[jobs[i].rule], jobs[i]);
}

void gpu_evaluate_rules(batch_field* g, gpu_rule_batch& batch)
{
    const auto count = batch.jobs.size();
    batch.values.resize(count);
    if (count == 0)
        return;
    const auto* signals = g->rule_signals.upload(batch.signals);
    const auto* rules = g->rules.upload(batch.rules);
    const auto* jobs = g->rule_jobs.upload(batch.jobs);
    g->rule_values.reserve(count);
    constexpr unsigned int threads = 128;
    evaluate_rule_jobs<<<(count + threads - 1) / threads, threads>>>(
        g->concentrations.data(), g->p.nv, signals, rules, jobs, g->rule_values.data(), count);
    CUDA_CHECK(cudaGetLastError());
    g->rule_values.download(batch.values);
    g->batches.rule_evaluations += count;
    g->batches.rule_bytes += batch.signals.size() * sizeof(gpu_rule_signal) + batch.rules.size() * sizeof(gpu_rule) +
                    count * (sizeof(gpu_rule_job) + sizeof(double));
}
} // namespace BioFVM
