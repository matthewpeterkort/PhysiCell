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

#include "BioFVM_matlab.h"
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace BioFVM{


namespace
{
using Matlab_UInt = std::uint32_t;

struct Matlab_Matrix_Header
{
    Matlab_UInt rows;
    Matlab_UInt columns;
    Matlab_UInt data_format;
    std::string name;
};

std::size_t element_size(Matlab_UInt data_format, const std::string& filename)
{
    switch (data_format)
    {
    case 0: return sizeof(double);
    case 1: return sizeof(float);
    case 2: return sizeof(std::int32_t);
    case 3: return sizeof(std::int16_t);
    case 4: return sizeof(std::uint16_t);
    case 5: return sizeof(std::uint8_t);
    default:
        throw std::runtime_error("Unsupported MATLAB v4 numeric type in " + filename);
    }
}

void read_exact(FILE* file, void* destination, std::size_t bytes, const std::string& filename)
{
    if (bytes && std::fread(destination, 1, bytes, file) != bytes)
        throw std::runtime_error("Truncated MATLAB v4 file " + filename);
}

Matlab_Matrix_Header read_header(FILE* file, const std::string& filename)
{
    Matlab_UInt type, imaginary, name_length;
    std::int32_t signed_rows, signed_columns;
    read_exact(file, &type, sizeof(type), filename);
    read_exact(file, &signed_rows, sizeof(signed_rows), filename);
    read_exact(file, &signed_columns, sizeof(signed_columns), filename);
    read_exact(file, &imaginary, sizeof(imaginary), filename);
    read_exact(file, &name_length, sizeof(name_length), filename);
    if (signed_rows < 0 || signed_columns < 0)
        throw std::runtime_error("MATLAB matrix dimensions must be nonnegative in " + filename);
    const auto rows = static_cast<Matlab_UInt>(signed_rows);
    const auto columns = static_cast<Matlab_UInt>(signed_columns);

    const auto numeric_format = type / 1000;
    const auto reserved = (type % 1000) / 100;
    const auto data_format = (type % 100) / 10;
    const auto matrix_type = type % 10;
    if (numeric_format != 0 || reserved != 0 || matrix_type != 0)
        throw std::runtime_error("Unsupported MATLAB v4 matrix header in " + filename);
    if (imaginary != 0)
        throw std::runtime_error("Complex MATLAB matrices are unsupported in " + filename);
    if (!name_length)
        throw std::runtime_error("MATLAB v4 variable name is empty in " + filename);

    const auto width = element_size(data_format, filename);
    const auto row_count = static_cast<std::size_t>(rows);
    const auto column_count = static_cast<std::size_t>(columns);
    if (column_count && row_count > std::numeric_limits<std::size_t>::max() / column_count)
        throw std::runtime_error("MATLAB matrix dimensions overflow in " + filename);
    const auto elements = row_count * column_count;
    if (elements > std::numeric_limits<std::size_t>::max() / width)
        throw std::runtime_error("MATLAB matrix payload size overflows in " + filename);
    const auto payload_bytes = elements * width;

    std::error_code error;
    const auto file_bytes = std::filesystem::file_size(filename, error);
    if (error)
        throw std::runtime_error("Cannot determine MATLAB file size for " + filename);
    constexpr auto fixed_header_bytes = 5 * sizeof(Matlab_UInt);
    const auto name_bytes = static_cast<std::uintmax_t>(name_length);
    if (name_bytes > std::numeric_limits<std::uintmax_t>::max() - fixed_header_bytes)
        throw std::runtime_error("MATLAB v4 variable name length overflows in " + filename);
    const auto header_bytes = fixed_header_bytes + name_bytes;
    if (header_bytes > file_bytes || payload_bytes > file_bytes - header_bytes)
        throw std::runtime_error("Truncated MATLAB v4 matrix payload in " + filename);
    if (name_bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("MATLAB v4 variable name is too large in " + filename);

    Matlab_Matrix_Header header{rows, columns, data_format, {}};
    header.name.resize(static_cast<std::size_t>(name_bytes));
    read_exact(file, header.name.data(), header.name.size(), filename);
    return header;
}

template <typename T>
void read_matrix_values(FILE* file, const Matlab_Matrix_Header& header,
                        std::vector<std::vector<double>>& output, const std::string& filename)
{
    std::vector<T> column(header.rows);
    for (Matlab_UInt j = 0; j < header.columns; ++j)
    {
        read_exact(file, column.data(), column.size() * sizeof(T), filename);
        for (Matlab_UInt i = 0; i < header.rows; ++i)
            output[i][j] = static_cast<double>(column[i]);
    }
}

std::vector<std::vector<double>> read_values(FILE* file, const Matlab_Matrix_Header& header,
                                             const std::string& filename)
{
    if (header.rows > std::vector<std::vector<double>>{}.max_size() ||
        header.columns > std::vector<double>{}.max_size())
        throw std::runtime_error("MATLAB matrix dimensions are too large in " + filename);
    std::vector<std::vector<double>> output(header.rows, std::vector<double>(header.columns));
    switch (header.data_format)
    {
    case 0: read_matrix_values<double>(file, header, output, filename); break;
    case 1: read_matrix_values<float>(file, header, output, filename); break;
    case 2: read_matrix_values<std::int32_t>(file, header, output, filename); break;
    case 3: read_matrix_values<std::int16_t>(file, header, output, filename); break;
    case 4: read_matrix_values<std::uint16_t>(file, header, output, filename); break;
    case 5: read_matrix_values<std::uint8_t>(file, header, output, filename); break;
    default: throw std::runtime_error("Unsupported MATLAB v4 numeric type in " + filename);
    }
    return output;
}

using Matlab_File = std::unique_ptr<FILE, decltype(&std::fclose)>;

Matlab_File open_matlab(const std::string& filename)
{
    Matlab_File file(std::fopen(filename.c_str(), "rb"), &std::fclose);
    if (!file)
        throw std::runtime_error("Cannot open MATLAB file " + filename);
    return file;
}
}

std::vector<std::vector<double>> read_matlab(std::string filename)
{
    auto file = open_matlab(filename);
    const auto header = read_header(file.get(), filename);
    return read_values(file.get(), header, filename);
}

named_vector_data read_matlab_with_names(std::string filename)
{
    auto file = open_matlab(filename);
    const auto header = read_header(file.get(), filename);
    named_vector_data output;
    output.names.push_back(header.name);
    output.data = read_values(file.get(), header, filename);
    return output;
}

FILE* write_matlab4_header( int nrows, int ncols, std::string filename, std::string variable_name )
{
 FILE* fp; 
 fp = fopen( filename.c_str() , "wb" );
 if( fp == NULL )
 {
  std::cout << "Error: could not open file " << filename << "!" << std::endl;
  return NULL;
 }
 
 typedef unsigned int UINT;
 UINT UINTs = sizeof(UINT);
 
 UINT temp;
 
 UINT type_numeric_format = 0; // little-endian assumed for now!
 UINT type_reserved = 0;
 UINT type_data_format = 0; // doubles for all entries 
 UINT type_matrix_type = 0; // full matrix, not sparse

 temp = 1000*type_numeric_format + 100*type_reserved + 10*type_data_format + type_matrix_type;
 fwrite( (char*) &temp , UINTs , 1 , fp );
 
// UINT rows = (UINT) number_of_data_entries; // storing data as rows
 UINT rows = (UINT) nrows; // size_of_each_datum; // storing data as cols
 fwrite( (char*) &rows , UINTs , 1, fp );
 
// UINT cols = (UINT) size_of_each_datum; // storing data as rows
 UINT cols = (UINT) ncols; // number_of_data_entries; // storing data as cols
 fwrite( (char*) &cols, UINTs , 1 , fp );
 
 UINT imag = 0; // no complex matrices!
 fwrite( (char*) &imag, UINTs, 1 , fp );
 
 UINT name_length = variable_name.size(); // strlen( variable_name );
 fwrite( (char*) &name_length, UINTs, 1 , fp );

 // this is the end of the 20-byte header 

 // write the name
 
 fwrite( variable_name.c_str() , name_length , 1 , fp );

 return fp; 
}

FILE* write_matlab_header( unsigned int rows, unsigned int cols, std::string filename, std::string variable_name )
{
 return write_matlab4_header( rows, cols, filename, variable_name );  
}

bool write_matlab4( std::vector< std::vector<double> > input, std::string filename , std::string variable_name )
{
 int number_of_data_entries = input.size();
 int size_of_each_datum = input[0].size();
 
 int rows = size_of_each_datum; // storing data as cols
 int cols = number_of_data_entries; // storing data as cols
 
 FILE* fp = write_matlab4_header( rows, cols ,  filename, variable_name ); 

 // // storing data as rows 
 // for( int j=0; j < size_of_each_datum ; j++ )
 // { 
  // for( int i=0; i < number_of_data_entries ; i++ )
  // {
   // fwrite( (char*) &(input[i])[j] , sizeof(double), 1 , fp );
  // }
 // }

 // storing data as cols 
 for( int i=0; i < number_of_data_entries ; i++ )
 {
  for( int j=0; j < size_of_each_datum ; j++ )
  {
   fwrite( (char*) &(input[i])[j] , sizeof(double), 1 , fp );
  }
 }
 
 fclose( fp );
 return true;
}

bool write_matlab( std::vector< std::vector<double> >& input , std::string filename )
{
 return write_matlab4( input, filename , "none" );
}

};
