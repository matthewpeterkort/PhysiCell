#pragma once

#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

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
    std::unique_ptr<std::FILE, decltype(&std::fclose)> handle;
    std::string path;
    std::size_t bytes = 0;

public:
    Binary_File(const std::string& filename, std::FILE* file)
        : handle(file, std::fclose), path(filename)
    {
        if (!handle)
            throw std::runtime_error("Cannot open snapshot payload " + path);
    }

    explicit Binary_File(const std::string& filename)
        : Binary_File(filename, std::fopen(filename.c_str(), "wb")) {}

    template<class T> requires std::is_trivially_copyable_v<T>
    void write(std::span<const T> values)
    {
        if (!values.empty() && std::fwrite(values.data(), sizeof(T), values.size(), handle.get()) != values.size())
            throw std::runtime_error("Cannot write snapshot payload " + path);
        bytes += values.size_bytes();
    }

    void rewind()
    {
        if (std::fseek(handle.get(), 0, SEEK_SET) != 0)
            throw std::runtime_error("Cannot seek in snapshot payload " + path);
    }

    void finish()
    {
        if (std::fflush(handle.get()) != 0)
            throw std::runtime_error("Cannot flush snapshot payload " + path);
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
        // Let the kernel begin writing large files while the next payload
        // is assembled. This optional hint provides no durability guarantee.
        if (bytes >= 1024 * 1024)
            (void)::sync_file_range(::fileno(handle.get()), 0, 0, SYNC_FILE_RANGE_WRITE);
#endif
        if (std::fclose(handle.release()) != 0)
            throw std::runtime_error("Cannot close snapshot payload " + path);
    }
};

} // namespace PhysiCell
