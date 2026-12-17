#pragma once

namespace BioFVM
{
// Private CUDA implementation detail. Included in the runtime translation unit.
static void gather_gradients(std::size_t work_items, const real* field, unsigned int nx, unsigned int ny,
                                        unsigned int nz, unsigned int nv, unsigned int ns,
                                        const unsigned int* voxels, std::size_t count,
                                        gpu_gradient_spacing spacing, real* values)
{
    Kokkos::parallel_for("gather_gradients", RowRange(execution(), 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<std::size_t>(flat);
        if (i >= count)
            return;
        sample_gradient(field, nx, ny, nz, nv, voxels[i / ns], i % ns, spacing, values + 3 * i);
    });
}

static void update_phenotype_rows(std::size_t work_items, const gpu_phenotype_input* inputs, gpu_phenotype_output* results,
                                              std::size_t count, real dt)
{
    Kokkos::parallel_for("update_phenotype_rows", RowRange(execution(), 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<std::size_t>(flat);
        if (i < count)
            results[i] = update_phenotype_values(inputs[i], dt);
    });
}

void gpu_update_phenotype(batch_field* g, real dt, const std::vector<gpu_phenotype_input>& inputs,
                          std::vector<gpu_phenotype_output>& results)
{
    const auto count = inputs.size();
    results.resize(count);
    if (count == 0)
        return;
    const auto* rows = g->phenotype_inputs.upload(inputs);
    g->phenotype_results.reserve(count);
    update_phenotype_rows(count, rows, g->phenotype_results.data(), count, dt);
    g->phenotype_results.download(results);
    g->batches.phenotype_bytes += count * (sizeof(gpu_phenotype_input) + sizeof(gpu_phenotype_output));
}

static void compute_division_rows(std::size_t work_items, const gpu_division_input* inputs, gpu_division_output* results,
                                              std::size_t count, unsigned int seed, std::uint64_t step)
{
    Kokkos::parallel_for("compute_division_rows", RowRange(execution(), 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<std::size_t>(flat);
        if (i < count)
            results[i] = compute_division_displacement(inputs[i], seed, step);
    });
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
    compute_division_rows(count,
        rows, g->division_results.data(), count, seed, step);
    g->division_results.download(results);
    g->batches.lifecycle_bytes += count * (sizeof(gpu_division_input) + sizeof(gpu_division_output));
}

static void select_transformation_rows(std::size_t work_items, const gpu_transformation_cell* cells, const real* rates,
                                                   int* targets, std::size_t count, real dt,
                                                   unsigned int seed, std::uint64_t step)
{
    Kokkos::parallel_for("select_transformation_rows", RowRange(execution(), 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<std::size_t>(flat);
        if (i < count)
            targets[i] = select_transformation(cells[i], rates, dt, seed, step);
    });
}

void gpu_evaluate_transformations(batch_field* g, real dt, unsigned int seed, std::uint64_t step,
                                  gpu_transformation_batch& batch)
{
    const auto count = batch.cells.size();
    batch.targets.resize(count);
    if (count == 0)
        return;
    const auto* cells = g->transformation_cells.upload(batch.cells);
    const auto* rates = g->transformation_rates.upload(batch.rates);
    g->transformation_targets.reserve(count);
    select_transformation_rows(count,
        cells, rates, g->transformation_targets.data(), count, dt, seed, step);
    g->transformation_targets.download(batch.targets);
    g->batches.lifecycle_bytes += count * (sizeof(gpu_transformation_cell) + sizeof(int)) + batch.rates.size() * sizeof(real);
}

static void evaluate_lifecycle_rows(std::size_t work_items, const gpu_lifecycle_cell* cells, const gpu_cycle_link* links,
                                                const gpu_death_choice* deaths, gpu_lifecycle_result* results,
                                                std::size_t count, real dt, unsigned int seed, std::uint64_t step)
{
    Kokkos::parallel_for("evaluate_lifecycle_rows", RowRange(execution(), 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<std::size_t>(flat);
        if (i < count)
            results[i] = evaluate_lifecycle(cells[i], links, deaths, dt, seed, step);
    });
}

void gpu_evaluate_lifecycle(batch_field* g, real dt, unsigned int seed, std::uint64_t step,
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
    evaluate_lifecycle_rows(count,
        cells, links, deaths, g->lifecycle_results.data(), count, dt, seed, step);
    g->lifecycle_results.download(batch.results);
    g->batches.lifecycle_bytes += count * (sizeof(gpu_lifecycle_cell) + sizeof(gpu_lifecycle_result)) +
        batch.links.size() * sizeof(gpu_cycle_link) + batch.deaths.size() * sizeof(gpu_death_choice);
}

static void evaluate_rule_jobs(std::size_t work_items, const real* density, unsigned int voxels,
                                           const gpu_rule_signal* signals, const gpu_rule* rules,
                                           const gpu_rule_job* jobs, real* values, std::size_t count)
{
    Kokkos::parallel_for("evaluate_rule_jobs", RowRange(execution(), 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto i = static_cast<std::size_t>(flat);
        if (i < count)
            values[i] = evaluate_density_rule(density, voxels, signals, rules[jobs[i].rule], jobs[i]);
    });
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
    evaluate_rule_jobs(count,
        g->concentrations.data(), g->p.nv, signals, rules, jobs, g->rule_values.data(), count);
    g->rule_values.download(batch.values);
    g->batches.rule_evaluations += count;
    g->batches.rule_bytes += batch.signals.size() * sizeof(gpu_rule_signal) + batch.rules.size() * sizeof(gpu_rule) +
                    count * (sizeof(gpu_rule_job) + sizeof(real));
}
} // namespace BioFVM
