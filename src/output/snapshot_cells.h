#pragma once

#include <cstdio>
#include <cstddef>
#include <span>
#include <vector>

#include "cuda/population.h"
#include "cell_model/cell.h"
#include "output/snapshot.h"

namespace PhysiCell
{

std::size_t write_cell_snapshot(const std::string& cell_path, const std::string& shared_path,
    std::size_t width, std::span<const std::size_t> shared_columns,
    int substrates, int type_count, int death_count, const BioFVM::resident_snapshot& snapshot,
    const std::vector<BioFVM::resident_type>& types, const Cell_Definitions& definitions,
    const Initial_Snapshot_Phenotype& initial_phenotype);

}
