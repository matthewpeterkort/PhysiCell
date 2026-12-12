/*
#############################################################################
# If you use BioFVM in your project, please cite BioFVM and the version     #
# number, such as below:                                                    #
#                                                                           #
# We solved the diffusion equations using BioFVM (Version 1.1.7) [1]        #
#                                                                           #
# [1] A. Ghaffarizadeh, S.H. Friedman, and P. Macklin, BioFVM: an efficient #
#    parallelized diffusive transport solver for 3-D biological simulations,#
#    Bioinformatics 32(8): 1256-8, 2016. DOI: 10.1093/bioinformatics/btv730 #
#                                                                           #
#############################################################################
#                                                                           #
# BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)   #
#                                                                           #
# Copyright (c) 2015-2025, Paul Macklin and the BioFVM Project              #
# All rights reserved.                                                      #
#                                                                           #
# Redistribution and use in source and binary forms, with or without        #
# modification, are permitted provided that the following conditions are    #
# met:                                                                      #
#                                                                           #
# 1. Redistributions of source code must retain the above copyright notice, #
# this list of conditions and the following disclaimer.                     #
#                                                                           #
# 2. Redistributions in binary form must reproduce the above copyright      #
# notice, this list of conditions and the following disclaimer in the       #
# documentation and/or other materials provided with the distribution.      #
#                                                                           #
# 3. Neither the name of the copyright holder nor the names of its          #
# contributors may be used to endorse or promote products derived from this #
# software without specific prior written permission.                       #
#                                                                           #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS       #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED #
# TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A           #
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER #
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,  #
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,       #
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR        #
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF    #
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING      #
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS        #
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.              #
#                                                                           #
#############################################################################
*/

#include "snapshot.h"
#include "binary_file.h"

#include <algorithm>
#include <stdexcept>

namespace PhysiCell
{

namespace
{
// Both legacy matrices start with voxel centers and volume. Only the
// concentration matrix has additional substrate rows.
void write_grid(const std::string& path, std::string_view name, const BioFVM::Cartesian_Mesh& mesh,
                std::size_t substrates, std::span<const double> values)
{
    const std::size_t voxels = mesh.voxel_count();
    const bool uniform = values.size() == substrates;
    const auto width = 4 + substrates;
    auto file = open_matlab_matrix(path, width, voxels, name);
    constexpr std::size_t batch = 16384;
    std::vector<double> rows(std::min(voxels, batch) * width);
    for (std::size_t start = 0; start < voxels; start += batch)
    {
        const auto count = std::min(batch, voxels - start);
        for (std::size_t i = 0; i < count; ++i)
        {
            auto* row = rows.data() + i * width;
            const auto center = mesh.voxel_center(start + i);
            std::copy(center.begin(), center.end(), row);
            row[3] = mesh.dV;
            for (std::size_t s = 0; s < substrates; ++s)
                row[4 + s] = values[uniform ? s : s * voxels + start + i];
        }
        file.write(std::span<const double>(rows.data(), count * width));
    }
    file.finish();
}
} // namespace

void write_snapshot_mesh(const std::string& path, const BioFVM::Cartesian_Mesh& mesh)
{
    write_grid(path, "mesh", mesh, 0, {});
}

std::string_view write_snapshot_field(const std::string& path, const BioFVM::Microenvironment& field,
                                      std::span<const double> values, Snapshot_Format format)
{
    const std::size_t voxels = field.number_of_voxels();
    const std::size_t substrates = field.number_of_densities();
    const bool uniform = values.size() == substrates;
    if (!uniform && values.size() != voxels * substrates)
        throw std::invalid_argument("Captured field size does not match the mesh");

    if (format == Snapshot_Format::compact)
    {
        Binary_File file(path);
        file.write(values);
        file.finish();
        return uniform ? "uniform-f64-le" : "substrate-major-f64-le";
    }

    write_grid(path, "multiscale_microenvironment", field.mesh, substrates, values);
    return {};
}

} // namespace PhysiCell
