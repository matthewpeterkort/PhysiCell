#pragma once

#include "io/snapshot/observations/context.h"
#include "io/snapshot/snapshot_projection.h"
#include "simulation/cell/model/phenotype.h"

namespace PhysiCell
{
inline BioFVM::resident_attack_state captured_attack(const Snapshot_Row& row)
{
    const auto& records = row.schema.snapshot.attacks.records;
    if (!records.empty()) return records[row.record];
    return {0, BioFVM::real(row.phenotype->cell_interactions.total_damage_delivered), BioFVM::gpu_no_contact};
}

struct contact_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "total_attack_time"; }, "min", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            return captured_attack(r).time;
        });
        visit([](auto) { return "contact_with_basement_membrane"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row&, unsigned int) {
            return false;
        });
    }
};

struct mechanics_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        using enum BioFVM::resident_behavior;
        visit([](auto) { return "cell_cell_adhesion_strength"; }, "micron/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(adhesion, 0, r.phenotype->mechanics.cell_cell_adhesion_strength);
        });
        visit([](auto) { return "cell_BM_adhesion_strength"; }, "micron/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(basement_adhesion, 0, r.phenotype->mechanics.cell_BM_adhesion_strength);
        });
        visit([](auto) { return "cell_cell_repulsion_strength"; }, "micron/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(repulsion, 0, r.phenotype->mechanics.cell_cell_repulsion_strength);
        });
        visit([](auto) { return "cell_BM_repulsion_strength"; }, "micron/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(basement_repulsion, 0, r.phenotype->mechanics.cell_BM_repulsion_strength);
        });
        visit([](auto) { return "cell_adhesion_affinities"; }, "none", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            const auto& snapshot = r.schema.snapshot;
            const auto profile = snapshot.cell(r.record).adhesion.affinity_profile;
            const auto base = !r.initial && profile ?
                double((*snapshot.adhesion.profiles)[std::size_t(profile - 1) * r.schema.type_count + i]) :
                r.phenotype->mechanics.cell_adhesion_affinities[i];
            return r.resolve(adhesion_affinity, i, base);
        });
        visit([](auto) { return "relative_maximum_adhesion_distance"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(adhesion_distance, 0, r.phenotype->mechanics.relative_maximum_adhesion_distance);
        });
        visit([](auto) { return "maximum_number_of_attachments"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.initial ? double(r.phenotype->mechanics.maximum_number_of_attachments) :
                double(r.schema.snapshot.cell(r.record).adhesion.attachment_limit);
        });
        visit([](auto) { return "attachment_elastic_constant"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(spring_elasticity, 0, r.phenotype->mechanics.attachment_elastic_constant);
        });
        visit([](auto) { return "attachment_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(attachment_rate, 0, r.phenotype->mechanics.attachment_rate);
        });
        visit([](auto) { return "detachment_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(detachment_rate, 0, r.phenotype->mechanics.detachment_rate);
        });
    }
};

struct interactions_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        using enum BioFVM::resident_behavior;
        visit([](auto) { return "apoptotic_phagocytosis_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(dead_phagocytosis, 0, r.phenotype->cell_interactions.apoptotic_phagocytosis_rate);
        });
        visit([](auto) { return "necrotic_phagocytosis_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(dead_phagocytosis, 1, r.phenotype->cell_interactions.necrotic_phagocytosis_rate);
        });
        visit([](auto) { return "other_dead_phagocytosis_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(dead_phagocytosis, 2, r.phenotype->cell_interactions.other_dead_phagocytosis_rate);
        });
        visit([](auto) { return "live_phagocytosis_rates"; }, "1/min", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            return r.resolve(live_phagocytosis, i, r.phenotype->cell_interactions.live_phagocytosis_rates[i]);
        });
        visit([](auto) { return "attack_rates"; }, "1/min", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            return r.resolve(attack, i, r.phenotype->cell_interactions.attack_rates[i]);
        });
        visit([](auto) { return "immunogenicities"; }, "none", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            return r.resolve(immunogenicity, i, r.phenotype->cell_interactions.immunogenicities[i]);
        });
        visit([](auto) { return "attack_target"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto target = captured_attack(r).target;
            return target == BioFVM::gpu_no_contact ? -1.0 : double(snapshot_id_matrix_value(r.schema.snapshot.id(target)));
        });
        visit([](auto) { return "attack_damage_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(attack_damage, 0, r.phenotype->cell_interactions.attack_damage_rate);
        });
        visit([](auto) { return "attack_duration"; }, "min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.resolve(attack_duration, 0, r.phenotype->cell_interactions.attack_duration);
        });
        visit([](auto) { return "attack_total_damage_delivered"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            return captured_attack(r).delivered;
        });
        visit([](auto) { return "fusion_rates"; }, "1/min", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            return r.resolve(fusion, i, r.phenotype->cell_interactions.fusion_rates[i]);
        });
        visit([](auto) { return "transformation_rates"; }, "1/min", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            return r.resolve(transformation, i, r.phenotype->cell_transformations.transformation_rates[i]);
        });
        visit([](auto) { return "asymmetric_division_probabilities"; }, "none", schema.type_count, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            return r.resolve(asymmetric_division, i, r.phenotype->cycle.asymmetric_division.asymmetric_division_probabilities[i]);
        });
        visit([](auto) { return "damage"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            return r.schema.snapshot.cell(r.record).phenotype.damage;
        });
        visit([](auto) { return "damage_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.schema.snapshot.cell(r.record).phenotype.damage_rate;
        });
        visit([](auto) { return "damage_repair_rate"; }, "1/min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            return r.schema.snapshot.cell(r.record).phenotype.repair_rate;
        });
    }
};
}
