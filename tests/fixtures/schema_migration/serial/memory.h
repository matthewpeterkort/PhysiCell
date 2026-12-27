
#include <sys/mman.h>

namespace BioFVM
{
struct phase_event
{
    void record(const ExecutionSpace&) {}
    void wait(const ExecutionSpace&) {}
};

using device_address = std::uintptr_t;
inline size_t page_granularity(int) { return 4096; }

inline void reserve_pages(device_address& base, size_t size)
{
    auto* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    base = reinterpret_cast<device_address>(p);
}

inline void release_pages(device_address base, size_t size)
{
    munmap(reinterpret_cast<void*>(base), size);
}

inline void map_device_pages(device_address, size_t, int) {}

inline void discard_pages(device_address base, size_t size)
{
    madvise(reinterpret_cast<void*>(base), size, MADV_DONTNEED);
}

inline void unmap_pages(device_address base, size_t size) { discard_pages(base, size); }
}
