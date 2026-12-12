#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace BioFVM
{
inline void check_cuda(cudaError_t status, const char* operation, const char* file, int line)
{
    if (status == cudaSuccess)
        return;
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("[BioFVM-CUDA] ") + operation + " failed at " + file + ":" +
                             std::to_string(line) + ": " + cudaGetErrorString(status));
}

#define CUDA_CHECK(call)                                                       \
    check_cuda((call), #call, __FILE__, __LINE__)

class pinned_snapshot_transfer
{
    static constexpr std::size_t max_bytes = 4 * 1024 * 1024;
    std::size_t capacity;
    void* staging = nullptr;

public:
    explicit pinned_snapshot_transfer(std::size_t bytes) : capacity(std::min(bytes, max_bytes))
    {
        CUDA_CHECK(cudaMallocHost(&staging, capacity));
    }
    pinned_snapshot_transfer(const pinned_snapshot_transfer&) = delete;
    pinned_snapshot_transfer& operator=(const pinned_snapshot_transfer&) = delete;
    ~pinned_snapshot_transfer() { cudaFreeHost(staging); }

    void download(void* destination, const void* source, std::size_t bytes) const
    {
        auto* output = static_cast<std::byte*>(destination);
        const auto* input = static_cast<const std::byte*>(source);
        for (std::size_t offset = 0; offset < bytes;)
        {
            const auto count = std::min(capacity, bytes - offset);
            CUDA_CHECK(cudaMemcpy(staging, input + offset, count, cudaMemcpyDeviceToHost));
            std::memcpy(output + offset, staging, count);
            offset += count;
        }
    }
};

// Device storage never grows implicitly. A larger allocation discards the
// old contents, so callers must refill or upload it before launching a kernel.
template<class T>
class device_buffer
{
    static_assert(std::is_trivially_copyable_v<T>);
    struct deleter
    {
        void operator()(T* ptr) const noexcept { (void)cudaFree(ptr); }
    };
    std::unique_ptr<T, deleter> storage;
    std::size_t allocated = 0;

public:
    [[nodiscard]] T* data() const noexcept { return storage.get(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return storage ? allocated : 0; }

    [[nodiscard]] cudaError_t try_reserve(std::size_t count)
    {
        if (count <= capacity())
            return cudaSuccess;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("CUDA buffer size overflows size_t");
        if (storage)
        {
            // Release scratch first to avoid a transient double allocation.
            CUDA_CHECK(cudaFree(storage.release()));
        }
        T* next = nullptr;
        const auto status = cudaMalloc(&next, count * sizeof(T));
        if (status == cudaSuccess)
        {
            storage.reset(next);
            allocated = count;
        }
        return status;
    }

    void reserve(std::size_t count)
    {
        const auto status = try_reserve(count);
        if (status != cudaSuccess)
        {
            const auto allocation = "cudaMalloc(" + std::to_string(count * sizeof(T)) + " bytes)";
            check_cuda(status, allocation.c_str(), __FILE__, __LINE__);
        }
    }

    const T* upload(std::span<const T> values)
    {
        reserve(values.size());
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(data(), values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
        return data();
    }

    void download(std::span<T> values) const
    {
        if (values.size() > capacity())
            throw std::length_error("CUDA download exceeds buffer capacity");
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(values.data(), data(), values.size_bytes(), cudaMemcpyDeviceToHost));
    }
};

static_assert(!std::is_copy_constructible_v<device_buffer<double>>);
static_assert(std::is_nothrow_move_constructible_v<device_buffer<double>>);
} // namespace BioFVM
