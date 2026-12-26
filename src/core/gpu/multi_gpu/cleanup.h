#pragma once

#include <cstdio>
#include <exception>

namespace BioFVM
{
inline void cleanup_device(int ordinal, auto cleanup) noexcept
{
    try
    {
        cleanup();
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "GPU %d cleanup failed: %s\n", ordinal, error.what());
    }
    catch (...)
    {
        std::fprintf(stderr, "GPU %d cleanup failed\n", ordinal);
    }
}

// During unwinding, attempt every peer before the primary and preserve
// the original launch error even if a queue or driver also fails.
inline void cleanup_devices(auto& devices, auto cleanup) noexcept
{
    for (auto it = devices.rbegin(); it != devices.rend(); ++it)
        cleanup_device(it->ordinal, [&] { cleanup(*it); });
}
} // namespace BioFVM
