#pragma once

#include <cstdio>
#include <exception>

namespace BioFVM
{
// During unwinding, attempt every peer before the primary and preserve
// the original launch error even if a queue or driver also fails.
inline void cleanup_devices(auto& devices, auto cleanup) noexcept
{
    for (auto it = devices.rbegin(); it != devices.rend(); ++it)
    {
        try
        {
            cleanup(*it);
        }
        catch (const std::exception& error)
        {
            std::fprintf(stderr, "GPU %d cleanup failed: %s\n", it->ordinal, error.what());
        }
        catch (...)
        {
            std::fprintf(stderr, "GPU %d cleanup failed\n", it->ordinal);
        }
    }
}
} // namespace BioFVM
