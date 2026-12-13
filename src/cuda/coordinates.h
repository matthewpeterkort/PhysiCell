#pragma once

#include "precision.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#if defined(__CUDACC__)
#define PC_COORDINATE_FN __host__ __device__
#else
#define PC_COORDINATE_FN
#endif

namespace BioFVM {

// Subtract ticks before any conversion to float. The full difference of two
// signed coordinates needs 33 bits, even when both positions fit in 32.
class fixed_coordinate
{
    static constexpr std::int32_t invalid = INT32_MIN;
    std::int32_t count;

    PC_COORDINATE_FN static std::int32_t rounded(double ticks)
    {
        if (!(ticks > double(INT32_MIN) + 0.5 && ticks < double(INT32_MAX) + 0.5))
            return invalid;
        return static_cast<std::int32_t>(round(ticks));
    }

public:
    static constexpr int scale = 100000;

    fixed_coordinate() = default;
    PC_COORDINATE_FN fixed_coordinate(double local) : count(rounded(local * scale)) {}
    PC_COORDINATE_FN bool valid() const { return count != invalid; }
    PC_COORDINATE_FN double local() const { return static_cast<double>(count) / scale; }
    PC_COORDINATE_FN std::int32_t ticks() const { return count; }

    PC_COORDINATE_FN static fixed_coordinate from_ticks(std::int32_t ticks)
    {
        fixed_coordinate result;
        result.count = ticks;
        return result;
    }

    PC_COORDINATE_FN void move(real amount)
    {
        const real ticks = round(amount * scale);
        if (!valid() || !(ticks > -real(4294967296.0) && ticks < real(4294967296.0)))
        {
            count = invalid;
            return;
        }
        const auto next = static_cast<std::int64_t>(count) + static_cast<std::int64_t>(ticks);
        count = next > INT32_MIN && next <= INT32_MAX ? static_cast<std::int32_t>(next) : invalid;
    }
};

#if PHYSICELL_FP32
using coordinate = fixed_coordinate;
#else
using coordinate = double;
#endif

PC_COORDINATE_FN inline double local_um(fixed_coordinate x) { return x.local(); }
PC_COORDINATE_FN inline double local_um(double x) { return x; }
PC_COORDINATE_FN inline real local_real(fixed_coordinate x) { return real(x.ticks()) / fixed_coordinate::scale; }
PC_COORDINATE_FN inline double local_real(double x) { return x; }
PC_COORDINATE_FN inline bool valid_coordinate(fixed_coordinate x) { return x.valid(); }
PC_COORDINATE_FN inline bool valid_coordinate(double) { return true; }

PC_COORDINATE_FN inline real coordinate_delta(fixed_coordinate a, fixed_coordinate b)
{
    const auto ticks = static_cast<std::int64_t>(a.ticks()) - b.ticks();
    return static_cast<real>(ticks) / fixed_coordinate::scale;
}

PC_COORDINATE_FN inline double coordinate_delta(double a, double b) { return a - b; }

PC_COORDINATE_FN inline void move_coordinate(fixed_coordinate& point, real current, real previous = 0)
{
    point.move(current + previous);
}

PC_COORDINATE_FN inline void move_coordinate(double& point, double current, double previous = 0)
{
    point += current;
    point += previous;
}

PC_COORDINATE_FN inline void merge_coordinate(fixed_coordinate& source, fixed_coordinate other,
                                               real, real other_volume, real inverse)
{
    source.move(coordinate_delta(other, source) * (other_volume * inverse));
}

PC_COORDINATE_FN inline void merge_coordinate(double& source, double other, real volume,
                                               real other_volume, real inverse)
{
    source *= volume;
    source += other_volume * other;
    source *= inverse;
}

struct position_frame
{
    double origin[3]{};

    PC_COORDINATE_FN double world(coordinate x, int axis) const
    {
        return local_um(x) + origin[axis];
    }
};

inline position_frame centered_frame(const double* bounds)
{
    position_frame frame{};
#if PHYSICELL_FP32
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto half = (bounds[axis + 3] - bounds[axis]) * 0.5;
        if (!fixed_coordinate(half).valid())
            throw std::length_error("FP32 position range exceeded. Use PRECISION=fp64 for this domain.");
        frame.origin[axis] = bounds[axis] + half;
    }
#else
    (void)bounds;
#endif
    return frame;
}

static_assert(sizeof(coordinate) == sizeof(real));

} // namespace BioFVM

#undef PC_COORDINATE_FN
