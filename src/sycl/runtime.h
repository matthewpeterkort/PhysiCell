#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/free_function_queries.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace intel_gpu
{
using namespace std::literals;

inline std::vector<sycl::device> visible_devices()
{
    const auto* target = std::getenv("PHYSICELL_SYCL_DEVICE");
    if (target && "cpu"sv == target)
        return {sycl::device(sycl::cpu_selector_v)};
    if (target && "gpu"sv != target)
        throw std::invalid_argument("PHYSICELL_SYCL_DEVICE must be gpu or cpu");

    std::vector<sycl::device> result;
    for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::info::device::vendor_id>() == 0x8086)
            result.push_back(device);
    return result;
}

inline auto async_errors = [](sycl::exception_list errors) {
    if (errors.size())
        std::rethrow_exception(*errors.begin());
};

inline std::vector<sycl::queue>& queues()
{
    static auto all = [] {
        const auto devices = visible_devices();
        if (devices.empty())
            throw std::runtime_error("No Intel GPU visible through Level Zero. Check sycl-ls and ONEAPI_DEVICE_SELECTOR.");
        const sycl::context context(devices, async_errors);
        std::vector<sycl::queue> result;
        for (const auto& device : devices)
        {
            if (!device.has(sycl::aspect::fp64) || !device.has(sycl::aspect::atomic64) ||
                !device.has(sycl::aspect::usm_device_allocations) || !device.has(sycl::aspect::usm_host_allocations))
                throw std::runtime_error("SYCL device requires FP64, 64-bit atomics, and device and host USM");
            result.emplace_back(context, device, async_errors, sycl::property::queue::in_order{});
        }
        return result;
    }();
    return all;
}

inline thread_local int ordinal = 0;
inline sycl::queue& queue() { return queues().at(ordinal); }
using stream_handle = std::unique_ptr<sycl::queue>;
inline sycl::queue& stream(const stream_handle& other) { return other ? *other : queue(); }

struct grid_size
{
    std::size_t x, y;
    grid_size(std::size_t x, std::size_t y = 1) : x(x), y(y) {}
};

template<class Kernel, class... Args>
void launch(grid_size grid, std::size_t threads, const stream_handle& other, Kernel kernel, Args... args)
{
    const sycl::nd_range<2> range({grid.y, grid.x * threads}, {1, threads});
    stream(other).parallel_for(range, [=](sycl::nd_item<2>) { kernel(args...); });
}

inline auto item() { return sycl::ext::oneapi::this_work_item::get_nd_item<2>(); }
inline unsigned int blockIdx_x() { return item().get_group(1); }
inline unsigned int blockIdx_y() { return item().get_group(0); }
inline unsigned int blockDim_x() { return item().get_local_range(1); }
inline unsigned int threadIdx_x() { return item().get_local_id(1); }

template<int Size, class T, class Combine>
T reduce_block(T value, Combine combine)
{
    const auto group = item().get_group();
    auto scratch = sycl::ext::oneapi::group_local_memory_for_overwrite<T[Size]>(group);
    const auto lane = threadIdx_x();
    (*scratch)[lane] = value;
    for (auto offset = Size / 2; offset; offset /= 2)
    {
        sycl::group_barrier(group);
        if (lane < offset)
            (*scratch)[lane] = combine((*scratch)[lane], (*scratch)[lane + offset]);
    }
    sycl::group_barrier(group);
    return (*scratch)[0];
}

template<class T, sycl::memory_scope Scope = sycl::memory_scope::device>
using atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, Scope, sycl::access::address_space::global_space>;
} // namespace intel_gpu

namespace BioFVM
{
using std::min;
using std::max;
using std::isfinite;
using dim3 = intel_gpu::grid_size;
using cudaStream_t = intel_gpu::stream_handle;
using cudaEvent_t = std::unique_ptr<sycl::event>;
enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation, cudaErrorInvalidValue };
enum CopyDirection { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
constexpr int cudaHostAllocMapped = 1, cudaHostAllocPortable = 2;
constexpr int cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2;
inline const char* cudaGetErrorString(cudaError_t code)
{
    return code == cudaErrorMemoryAllocation ? "SYCL allocation failed" : "Invalid argument";
}

// SYCL submissions report synchronous errors by exception. Asynchronous
// failures are delivered at the same waits as host reads and phase joins.
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize()
{
    intel_gpu::queue().wait_and_throw();
    return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* id) { *id = intel_gpu::ordinal; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int id) { intel_gpu::ordinal = id; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, int)
{
    *event = std::make_unique<sycl::event>();
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(const cudaEvent_t& event, const cudaStream_t& stream = nullptr)
{
    *event = intel_gpu::stream(stream).ext_oneapi_submit_barrier();
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(const cudaStream_t& stream, const cudaEvent_t& event, int)
{
    intel_gpu::stream(stream).ext_oneapi_submit_barrier({*event});
    return cudaSuccess;
}
inline void cudaEventDestroy(cudaEvent_t& event) { event.reset(); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, int)
{
    const auto& q = intel_gpu::queue();
    *stream = std::make_unique<sycl::queue>(q.get_context(), q.get_device(), intel_gpu::async_errors,
                                          sycl::property::queue::in_order{});
    return cudaSuccess;
}
inline void cudaStreamSynchronize(const cudaStream_t& stream) { stream->wait(); }
inline void cudaStreamDestroy(cudaStream_t& stream) { stream.reset(); }

template<class T>
cudaError_t cudaMalloc(T** target, std::size_t bytes)
{
    *target = static_cast<T*>(sycl::malloc_device(bytes, intel_gpu::queue()));
    return *target ? cudaSuccess : cudaErrorMemoryAllocation;
}
template<class T>
cudaError_t cudaMallocHost(T** target, std::size_t bytes)
{
    *target = static_cast<T*>(sycl::malloc_host(bytes, intel_gpu::queue()));
    return *target ? cudaSuccess : cudaErrorMemoryAllocation;
}
template<class T>
cudaError_t cudaHostAlloc(T** target, std::size_t bytes, int) { return cudaMallocHost(target, bytes); }
template<class T>
cudaError_t cudaHostGetDevicePointer(T** target, T* host, int)
{
    *target = host;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* ptr)
{
    if (ptr)
    {
        auto& q = intel_gpu::queue();
        q.wait();
        sycl::free(ptr, q);
    }
    return cudaSuccess;
}
inline void cudaFreeHost(void* ptr) { cudaFree(ptr); }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes, CopyDirection,
                                   const cudaStream_t& stream = nullptr)
{
    if (bytes)
        intel_gpu::stream(stream).memcpy(dst, src, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes, CopyDirection direction)
{
    cudaMemcpyAsync(dst, src, bytes, direction);
    return cudaDeviceSynchronize();
}
inline cudaError_t cudaMemsetAsync(void* dst, int value, std::size_t bytes)
{
    if (bytes)
        intel_gpu::queue().memset(dst, value, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2D(void* dst, std::size_t dst_pitch, const void* src, std::size_t src_pitch,
                               std::size_t width, std::size_t height, CopyDirection direction)
{
    for (std::size_t row = 0; row < height; ++row)
        cudaMemcpyAsync(static_cast<char*>(dst) + row * dst_pitch,
                        static_cast<const char*>(src) + row * src_pitch, width, direction);
    return cudaDeviceSynchronize();
}
inline cudaError_t cudaMemset(void* dst, int value, std::size_t bytes)
{
    cudaMemsetAsync(dst, value, bytes);
    return cudaDeviceSynchronize();
}

inline auto __double_as_longlong(double value) { return std::bit_cast<long long>(value); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline double __dadd_rn(double a, double b) { return a + b; }

template<class T> T atomicExch(T* p, T value) { return intel_gpu::atomic<T>(*p).exchange(value); }
template<class T> T atomicMin(T* p, T value) { return intel_gpu::atomic<T>(*p).fetch_min(value); }
template<class T> T atomicMax(T* p, T value) { return intel_gpu::atomic<T>(*p).fetch_max(value); }
template<class T> T atomicOr(T* p, T value) { return intel_gpu::atomic<T>(*p).fetch_or(value); }

template<class T> using system_atomic = intel_gpu::atomic<T, sycl::memory_scope::system>;
template<class T> T atomicExch_system(T* p, T value) { return system_atomic<T>(*p).exchange(value); }
template<class T> T atomicMin_system(T* p, T value) { return system_atomic<T>(*p).fetch_min(value); }
template<class T> T atomicMax_system(T* p, T value) { return system_atomic<T>(*p).fetch_max(value); }
template<class T> T atomicOr_system(T* p, T value) { return system_atomic<T>(*p).fetch_or(value); }
} // namespace BioFVM
