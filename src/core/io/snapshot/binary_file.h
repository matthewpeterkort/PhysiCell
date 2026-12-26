#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "simulation/precision.h"

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace PhysiCell
{

// Finish each payload before publishing its manifest. Destruction still
// closes the file if preparing a later batch throws.
class Binary_File
{
    struct Close
    {
        void operator()(std::FILE* file) const noexcept { std::fclose(file); }
    };
    std::unique_ptr<std::FILE, Close> handle;
    std::FILE* stream() const
    {
        if (!handle)
            throw std::logic_error("Closed snapshot payload");
        return handle.get();
    }
    std::string path;
    std::size_t bytes = 0;

public:
    explicit Binary_File(const std::string& filename)
        : handle(std::fopen(filename.c_str(), "wb")), path(filename)
    {
        if (!handle)
            throw std::runtime_error("Cannot open snapshot payload " + path);
    }

    template<class T> requires std::is_trivially_copyable_v<T>
    void write(std::span<const T> values)
    {
        auto* file = stream();
        if (!values.empty() && std::fwrite(values.data(), sizeof(T), values.size(), file) != values.size())
            throw std::runtime_error("Cannot write snapshot payload " + path);
        bytes += values.size_bytes();
    }

    void rewind()
    {
        if (std::fseek(stream(), 0, SEEK_SET) != 0)
            throw std::runtime_error("Cannot seek in snapshot payload " + path);
    }

    void finish()
    {
        auto* file = stream();
        if (std::fflush(file) != 0 || std::ferror(file))
            throw std::runtime_error("Cannot flush snapshot payload " + path);
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
        // Let the kernel begin writing large files while the next payload
        // is assembled. This optional hint provides no durability guarantee.
        if (bytes >= 1024 * 1024)
            (void)::sync_file_range(::fileno(file), 0, 0, SYNC_FILE_RANGE_WRITE);
#endif
        if (std::fclose(handle.release()) != 0)
            throw std::runtime_error("Cannot close snapshot payload " + path);
    }
};

// The decoder expects five little-endian int32 words followed by the
// variable name, without a trailing zero.
[[nodiscard]] inline Binary_File open_matlab_matrix(const std::string& path,
    std::size_t rows, std::size_t columns, std::string_view name)
{
    static_assert(std::endian::native == std::endian::little &&
                  (sizeof(BioFVM::real) == 4 || sizeof(BioFVM::real) == 8) &&
                  std::numeric_limits<BioFVM::real>::is_iec559);
    using Word = std::int32_t;
    if (!std::in_range<Word>(rows) || !std::in_range<Word>(columns) ||
        name.empty() || !std::in_range<Word>(name.size()))
        throw std::invalid_argument("Invalid MATLAB v4 dimensions or variable name for " + path);

    const auto mopt = sizeof(BioFVM::real) == 4 ? 10 : 0;
    const std::array<Word, 5> header{mopt, static_cast<Word>(rows), static_cast<Word>(columns),
                                     0, static_cast<Word>(name.size())};
    Binary_File file(path);
    file.write(std::span<const Word>(header));
    file.write(std::span<const char>(name));
    return file;
}

} // namespace PhysiCell
