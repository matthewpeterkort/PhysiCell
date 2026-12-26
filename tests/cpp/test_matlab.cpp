#include <gtest/gtest.h>

#include "simulation/field/host/matlab.h"
#include "io/snapshot/binary_file.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

class Temporary_File
{
public:
    explicit Temporary_File(std::vector<unsigned char> contents)
        : path_(std::filesystem::temp_directory_path() /
                ("physicell_matlab_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".mat"))
    {
        std::ofstream file(path_, std::ios::binary);
        file.write(reinterpret_cast<const char*>(contents.data()),
                   static_cast<std::streamsize>(contents.size()));
        if (!file)
            throw std::runtime_error("Could not write MATLAB test fixture");
    }

    ~Temporary_File()
    {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    std::string path() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

template <typename T>
void append(std::vector<unsigned char>& bytes, T value)
{
    const auto* first = reinterpret_cast<const unsigned char*>(&value);
    bytes.insert(bytes.end(), first, first + sizeof(T));
}

std::vector<unsigned char> matrix(unsigned int format)
{
    std::vector<unsigned char> bytes;
    append(bytes, format * 10);
    append(bytes, 2u);
    append(bytes, 3u);
    append(bytes, 0u);
    const std::string name = "field";
    append(bytes, static_cast<unsigned int>(name.size()));
    bytes.insert(bytes.end(), name.begin(), name.end());
    switch (format)
    {
    case 0:
        for (double value : {1, -2, 3, -4, 5, -6})
            append(bytes, value);
        break;
    case 1:
        for (float value : {1, -2, 3, -4, 5, -6})
            append(bytes, value);
        break;
    case 2:
        for (std::int32_t value : {1, -2, 3, -4, 5, -6})
            append(bytes, value);
        break;
    case 3:
        for (std::int16_t value : {1, -2, 3, -4, 5, -6})
            append(bytes, value);
        break;
    case 4:
        for (std::uint16_t value : {1, 2, 3, 4, 5, 6})
            append(bytes, value);
        break;
    case 5:
        for (std::uint8_t value : {1, 2, 3, 4, 5, 6})
            append(bytes, value);
        break;
    default: throw std::logic_error("unknown test fixture format");
    }
    return bytes;
}

void expect_rejected(const std::vector<unsigned char>& contents)
{
    Temporary_File file(contents);
    bool rejected = false;
    try
    {
        (void)BioFVM::read_matlab(file.path());
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("Malformed MATLAB file was accepted");
}

void check_matrix(const std::vector<unsigned char>& contents, unsigned int format)
{
    Temporary_File file(contents);
    const auto values = BioFVM::read_matlab(file.path());
    if (values.size() != 2 || values[0].size() != 3 || values[1].size() != 3)
        throw std::runtime_error("MATLAB matrix dimensions were not preserved");
    const std::array<std::array<double, 3>, 2> signed_expected{{{{1, 3, 5}}, {{-2, -4, -6}}}};
    const std::array<std::array<double, 3>, 2> unsigned_expected{{{{1, 3, 5}}, {{2, 4, 6}}}};
    const auto& expected = format >= 4 ? unsigned_expected : signed_expected;
    for (std::size_t row = 0; row < expected.size(); ++row)
        for (std::size_t column = 0; column < expected[row].size(); ++column)
            if (values[row][column] != expected[row][column])
                throw std::runtime_error("MATLAB scalar conversion or matrix orientation changed");

}

void check_output()
{
    const Temporary_File file({});
    auto output = PhysiCell::open_matlab_matrix(file.path(), 2, 3, "field");
    const std::array<BioFVM::real, 6> data{1, -2, 3, -4, 5, -6};
    output.write(std::span<const BioFVM::real>(data));
    output.finish();

    // Dimensions must fit the signed v4 header. Reject them before opening
    // the destination so a failed save cannot truncate a valid matrix.
    bool rejected = false;
    try
    {
        const std::size_t too_large = std::numeric_limits<std::int32_t>::max() + 1U;
        (void)PhysiCell::open_matlab_matrix(file.path(), 2, too_large, "field");
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    std::ifstream input(file.path(), std::ios::binary);
    const std::vector<unsigned char> bytes(std::istreambuf_iterator<char>(input), {});
    if (!rejected || bytes != matrix(sizeof(BioFVM::real) == 4 ? 1 : 0))
        throw std::runtime_error("Incorrect MATLAB v4 header, name or payload");

#ifdef __linux__
    if (std::filesystem::is_character_file("/dev/full"))
    {
        try
        {
            auto full = PhysiCell::open_matlab_matrix("/dev/full", 2, 0, "cells");
            full.finish();
        }
        catch (const std::runtime_error&)
        {
            return;
        }
        throw std::runtime_error("Failed MATLAB v4 header flush was ignored");
    }
#endif
}

void check_malformed_files()
{
    expect_rejected({});
    auto complete = matrix(0);
    for (std::size_t length = 1; length < 20; ++length)
        expect_rejected({complete.begin(), complete.begin() + length});

    auto truncated_name = matrix(0);
    truncated_name.resize(22);
    expect_rejected(truncated_name);

    auto oversized_name = matrix(0);
    const std::uint32_t oversized = UINT32_MAX;
    std::memcpy(oversized_name.data() + 16, &oversized, sizeof(oversized));
    expect_rejected(oversized_name);

    auto truncated_payload = matrix(0);
    truncated_payload.pop_back();
    expect_rejected(truncated_payload);

    auto complex = matrix(0);
    complex[12] = 1;
    expect_rejected(complex);

    auto unsupported_format = matrix(0);
    unsupported_format[0] = 60;
    expect_rejected(unsupported_format);

    auto overflowing_dimensions = matrix(0);
    const std::uint32_t maximum = UINT32_MAX;
    std::memcpy(overflowing_dimensions.data() + 4, &maximum, sizeof(maximum));
    std::memcpy(overflowing_dimensions.data() + 8, &maximum, sizeof(maximum));
    expect_rejected(overflowing_dimensions);

    auto empty = matrix(0);
    const std::uint32_t zero = 0;
    std::memcpy(empty.data() + 8, &zero, sizeof(zero));
    empty.resize(25);
    const Temporary_File empty_file(empty);
    if (BioFVM::read_matlab(empty_file.path()) != std::vector<std::vector<double>>(2))
        throw std::runtime_error("MATLAB empty columns were not preserved");

    std::memcpy(empty.data() + 4, &maximum, sizeof(maximum));
    expect_rejected(empty);
}
}

TEST(MatlabV4, ReadsAllSupportedScalarFormats)
{
    for (unsigned int format = 0; format <= 5; ++format)
    {
        SCOPED_TRACE(format);
        EXPECT_NO_THROW(check_matrix(matrix(format), format));
    }
}

TEST(MatlabV4, WritesCorrectHeaderAndPayload)
{
    check_output();
}

TEST(MatlabV4, RejectsOperationsOnFinishedPayload)
{
    const Temporary_File file({});
    PhysiCell::Binary_File output(file.path());
    output.finish();
    EXPECT_THROW(output.finish(), std::logic_error);
    EXPECT_THROW(output.rewind(), std::logic_error);
    EXPECT_THROW(output.write(std::span<const char>("x")), std::logic_error);
}

TEST(MatlabV4, ValidatesHeadersAndDimensions)
{
    check_malformed_files();
}
