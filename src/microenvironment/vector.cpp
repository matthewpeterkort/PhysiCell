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

#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include "vector.h"

/* some global BioFVM strings */ 

namespace BioFVM{

/* faster operator overloading. multiplication and division are element-wise (Hadamard) */ 

void operator+=( std::vector<double>& v1, const std::vector<double>& v2 )
{
 const unsigned int n = v1.size();
 double* __restrict__ p1 = v1.data();
 const double* __restrict__ p2 = v2.data();
 for( unsigned int i=0; i < n ; i++ )
  p1[i] += p2[i];
 return;
}

void operator/=( std::vector<double>& v1, const std::vector<double>& v2 )
{
 const unsigned int n = v1.size();
 double* __restrict__ p1 = v1.data();
 const double* __restrict__ p2 = v2.data();
 for( unsigned int i=0; i < n ; i++ )
  p1[i] /= p2[i];
 return;
}

void operator*=( std::vector<double>& v1, const double& a )
{
 const unsigned int n = v1.size();
 double* __restrict__ p1 = v1.data();
 for( unsigned int i=0; i < n ; i++ )
  p1[i] *= a;
 return;
}

void operator/=( std::vector<double>& v1, const double& a )
{
 const double inv_a = 1.0 / a;
 const unsigned int n = v1.size();
 double* __restrict__ p1 = v1.data();
 for( unsigned int i=0; i < n ; i++ )
  p1[i] *= inv_a;
 return;
}

/* other commonly needed operations on vectors */ 

std::ostream& operator<<(std::ostream& os, const std::vector<double>& v )
{
 /*
 if( v.size() == 3 )
 {
  os << "x=\"" << v[0] << "\" y=\"" << v[1] << "\" z=\"" << v[2] << "\"" ; 
  return os; 
 }
 */

 for( unsigned int i=0; i < v.size(); i++ )
 { os << v[i] << " " ; }
 return os; 
}

namespace
{
void normalize_components(double* values, std::size_t size)
{
 double norm = 1e-32;
 for (std::size_t i = 0; i < size; ++i)
  norm += values[i] * values[i];
 norm = sqrt(norm);

 for (std::size_t i = 0; i < size; ++i)
  values[i] /= norm;

 if (norm <= 1e-16)
 {
  static const bool warned = [] {
   std::cout << "Warning and FYI: Very small vectors are normalized to 0 vector" << std::endl << std::endl;
   return true;
  }();
  (void)warned;
  for (std::size_t i = 0; i < size; ++i)
   values[i] = 0.0;
 }
}
}

void normalize(std::array<double, 3>* values)
{
 normalize_components(values->data(), values->size());
}

void operator*=(std::array<double, 3>& values, double scale)
{
 for (auto& coordinate : values)
  coordinate *= scale;
}

 
/* axpy and related BLAS-type operations */ 

void axpy( std::vector<double>* y, const std::vector<double>& a , const std::vector<double>& x )
{
 const unsigned int n = (*y).size();
 double* __restrict__ py = (*y).data();
 const double* __restrict__ pa = a.data();
 const double* __restrict__ px = x.data();
 for( unsigned int i=0; i < n ; i++ )
  py[i] += pa[i] * px[i];
 return;
}

void csv_to_vector(const char* cursor, std::vector<double>& values)
{
    values.clear();
    while (*cursor)
    {
        const auto character = static_cast<unsigned char>(*cursor);
        if (!std::isdigit(character) && character != '.' && character != '-' &&
            character != 'e' && character != 'E')
        {
            ++cursor;
            continue;
        }
        char* end = nullptr;
        const auto value = std::strtod(cursor, &end);
        if (end == cursor || !std::isfinite(value))
            throw std::invalid_argument("Invalid numeric value in configuration or CSV");
        values.push_back(value);
        cursor = end;
    }
}

}
