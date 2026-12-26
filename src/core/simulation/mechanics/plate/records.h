#pragma once

#include "simulation/mechanics/plate/extrusion.h"
#include "simulation/mechanics/plate/footprint.h"
#include "simulation/mechanics/voronoi/parameters.h"

#include <span>
#include <vector>

namespace BioFVM
{
struct plate_requirements
{
    bool attachment{}, vertical{}, extrusion{}, spreading{};

    static plate_requirements resolve(std::span<const plate_parameters> types)
    {
        if (types.empty()) return {};
        plate_requirements result{true, types.front().vertical};
        for (const auto& type : types)
        {
            result.extrusion |= type.extrusion.initiation_per_min > 0;
            result.spreading |= type.spreading.target_area > 0;
        }
        return result;
    }
};

template<class T> struct plate_rows
{
    bool tracked{};
    std::vector<T> rows;

    template<class Download> void capture(const T* source, std::size_t count, Download download)
    {
        tracked = source != nullptr;
        rows.resize(tracked ? count : 0);
        if (!rows.empty()) download(rows.data(), source, count * sizeof(T));
    }
};

struct attachment_snapshot : plate_rows<plate_attachment>
{
    bool vertical{};
};
struct extrusion_snapshot : plate_rows<live_extrusion> {};
struct footprint_snapshot : plate_rows<cell_footprint>
{
    coating_disk coating{};
};
struct sheet_snapshot : plate_rows<voronoi::observation>
{
    bool basal_fibers{}, anchorage{};
};
}
