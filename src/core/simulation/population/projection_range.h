#pragma once

#include <cstddef>
#include <stdexcept>

namespace BioFVM
{
// Only the current frame may borrow the live population for deferred reads.
class projection_range
{
    std::size_t count{};

  public:
    void invalidate() noexcept { count = 0; }
    void publish(std::size_t rows) noexcept { count = rows; }
    void validate(std::size_t offset, std::size_t rows, std::size_t volumes) const
    {
        if (offset > count || rows > count - offset || (volumes && volumes != rows))
            throw std::invalid_argument("Invalid snapshot row range");
    }
};
}
