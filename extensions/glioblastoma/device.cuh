#pragma once

#include "contacts.cuh"

namespace BioFVM::extensions::glioblastoma
{
struct Model::Device
{
    OxygenResponse phenotype;
    device_buffer<Car> cars;

    explicit Device(const Model& model) : phenotype{model.tumor}
    {
        cars.upload(model.cars);
    }

    void contacts(const ContactPhase& step) const
    {
        const auto& tumor = phenotype.tumor;
        const contact_events events{step.scratch[0], step.scratch[1]};
        step.dispatch([&](auto first, auto count) {
            resolve_springs(static_cast<std::size_t>(count) * resident_block, first, step.cells, events, cars.data(), tumor.type,
                tumor.break_distance * tumor.break_distance, step.velocities, step.dt, step.epoch);
        });
        step.dispatch([&](auto first, auto count) {
            dock_and_update_motility(static_cast<std::size_t>(count) * resident_block, first, step.cells, events, cars.data(), tumor.type,
                step.density, step.nx, step.ny, step.nz, step.voxels, step.spacing, step.dt, step.epoch);
        });
        step.dispatch([&](auto first, auto count) {
            commit_contacts(static_cast<std::size_t>(count) * resident_block, first, step.cells, events, tumor.type, tumor.apoptosis,
                                                       tumor.defer_exchange_after_kill && !step.phenotype_due);
        });
    }
};
}
