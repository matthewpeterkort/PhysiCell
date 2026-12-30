#pragma once

#include "simulation/population/lifecycle/commit.h"
#include "simulation/mechanics/population/springs/links.h"
#include "simulation/population/phenotype/cycle/type_change.h"
#include "simulation/mechanics/motion/movement.h"
#include "simulation/spatial/bin_membership.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION void resident_divide_cell(const resident_view& view, gpu_motion_step grids,
                                            std::uint64_t epoch, cell_slot slot,
                                            cell_slot daughter_slot, gpu_cell_id daughter_id)
{
    auto& parent = view.cells[slot];
    parent.divide = false;
    resident_disconnect(view, slot);
    const auto orientation = view.kinematics.orientation(slot);
    const auto geometry = view.volume.geometry(slot, parent.type);
    const gpu_division_input input{{orientation.axes[0], orientation.axes[1], orientation.axes[2]},
        view.mechanical_radius(slot), view.cycle.types[geometry].polarity, parent.id};
    const auto dimension = grids.diffusion_grid.dimension;
    const auto split = compute_division_displacement(input, view.runtime.seed, epoch, dimension);
    view.volume.partition(slot, parent.volume);
    auto& daughter = view.cells.inherit(slot, daughter_slot, daughter_id);
    view.volume.inherit(slot, daughter_slot);
    view.internalized.divide(slot, daughter_slot);
    view.substrates.inherit(slot, daughter_slot);
    view.secretion.inherit(slot, daughter_slot);
    view.hypoxia.inherit(slot, daughter_slot);
    view.temporal_adaptation.inherit(slot, daughter_slot);
    view.temporal_twiddle.inherit(slot, daughter_slot);
    view.temporal_memory.inherit(slot, daughter_slot);
    view.temporal_persistence.inherit(slot, daughter_slot);
    view.kinematics.inherit(slot, daughter_slot);
    view.cycle.copy(slot, daughter_slot);
    view.rates.copy(slot, daughter_slot);
    view.plate.divide(slot, daughter_slot, view.environment.types, parent.type);
    view.extrusion.inherit(slot, daughter_slot);
    view.footprints.divide(slot, daughter_slot, parent, view.environment.types, view.plate.attached(slot));
    view.intracellular.divide(slot, daughter_slot);
    view.chemistry.divide(slot, daughter_slot, parent.type, view.runtime.seed, daughter_id);
    view.lineage.divide(slot, daughter_slot, parent.id, daughter_id);
    view.metabolism.inherit(slot, daughter_slot);
    view.atp_rates.inherit(slot, daughter_slot);
    view.buffer.inherit(slot, daughter_slot);
    view.biosynthesis.inherit(slot, daughter_slot);
    view.rule_state.inherit(slot, daughter_slot);
    view.custom_data.divide(slot, daughter_slot);
    view.adhesion.inherit(slot, daughter_slot);
    view.attachment_limits.inherit(slot, daughter_slot);
    view.cell_damage.inherit(slot, daughter_slot);
    view.springs.divide(daughter_slot);
    view.attacks.divide(slot, daughter_slot);
    view.volume.finish_division(slot, daughter_slot, view.chemistry.persistent.mitosis,
                                view.chemistry.profiles(), parent.type);
    if (view.cycle.types[parent.type].asymmetric)
    {
        auto random = cell_random(view.runtime.seed, epoch, daughter.id, 13, 0);
        const auto* probabilities = view.cycle.asymmetric_probabilities + parent.type * view.cycle.types_count;
        real symmetric_adjustment = 0;
        if (view.rule_program.rates.offsets)
        {
            real total = 0;
            for (unsigned int type = 0; type < view.cycle.types_count; ++type)
                total += view.rule_value(slot, resident_behavior::asymmetric_division, type, probabilities[type]);
            symmetric_adjustment = Kokkos::max(real(0), total - real(1));
            const auto symmetric = view.rule_value(slot, resident_behavior::asymmetric_division, parent.type,
                                                   probabilities[parent.type]);
            if (symmetric_adjustment > symmetric + real(8) * std::numeric_limits<real>::epsilon())
                set_bits(&view.runtime.control->exhausted, invalid_division_probabilities, view.runtime.distributed);
        }
        for (unsigned int type = 0; type < view.cycle.types_count; ++type)
        {
            auto probability = view.rule_value(slot, resident_behavior::asymmetric_division, type, probabilities[type]);
            if (type == parent.type)
                probability = Kokkos::max(real(0), probability - symmetric_adjustment);
            if (random <= probability)
            {
                if (type != parent.type)
                {
                    resident_change_type(view, daughter_slot, type);
                }
                break;
            }
            random -= probability;
        }
    }
    view.kinematics.birth(daughter_slot, daughter.kinematics, view.runtime.seed, epoch, daughter.id, is_planar(dimension));
    auto& parent_location = view.kinematics.location(slot);
    auto& daughter_location = view.kinematics.location(daughter_slot);
    view.kinematics.separate(parent_location, daughter_location, split, view.environment.well);
    resident_rebin(view, daughter_location, daughter, grids);
    resident_rebin(view, parent_location, parent, grids);
    view.spatial.append_to_bin(daughter_slot, daughter_location.mechanics_voxel);
    resident_commit_bin(view, slot);
}
}
