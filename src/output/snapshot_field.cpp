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
#include "microenvironment/matlab.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace PhysiCell
{

std::string_view write_snapshot_field(const std::string& path, const BioFVM::Microenvironment& field,
                                      std::span<const double> values, Snapshot_Format format)
{
    static_assert(std::endian::native == std::endian::little &&
                  sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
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

    // The legacy matrix includes XYZ and voxel volume in each record.
    const auto width = 4 + substrates;
    Binary_File file(path, BioFVM::write_matlab_header(width, voxels, path, "multiscale_microenvironment"));
    constexpr std::size_t batch = 16384;
    std::vector<double> rows(std::min(voxels, batch) * width);
    for (std::size_t start = 0; start < voxels; start += batch)
    {
        const auto count = std::min(batch, voxels - start);
        for (std::size_t i = 0; i < count; ++i)
        {
            auto* row = rows.data() + i * width;
            const auto center = field.mesh.voxel_center(start + i);
            std::copy(center.begin(), center.end(), row);
            row[3] = field.mesh.dV;
            for (std::size_t s = 0; s < substrates; ++s)
                row[4 + s] = values[uniform ? s : s * voxels + start + i];
        }
        file.write(std::span<const double>(rows.data(), count * width));
    }
    file.finish();
    return {};
}

} // namespace PhysiCell
