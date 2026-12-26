#pragma once

#include <cstdio>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "simulation/population/snapshot.h"
#include "simulation/cell/model/cell_definitions.h"
#include "io/snapshot/snapshot.h"

namespace PhysiCell
{

struct Snapshot_Schema;
struct Snapshot_Label;

struct Snapshot_Id_Files
{
    std::string cells;
    std::string attack_targets;
    std::size_t attack_target_count = 0;
};

Snapshot_Id_Files write_snapshot_ids(const std::string& base, const BioFVM::resident_snapshot& snapshot);

std::size_t write_cell_snapshot(const std::string& cell_path, const std::string& shared_path,
    std::size_t width, std::span<const std::size_t> shared_columns,
    int substrates, int type_count, int death_count, const BioFVM::resident_snapshot& snapshot,
    const std::vector<BioFVM::resident_type>& types, const Cell_Definitions& definitions,
    const Initial_Snapshot_Phenotype& initial_phenotype, bool legacy_phase_timer,
    const Snapshot_Schema& frame, std::span<const Snapshot_Label> labels);

}
