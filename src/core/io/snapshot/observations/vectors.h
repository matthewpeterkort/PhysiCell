#pragma once

#include "io/snapshot/observations/context.h"

namespace PhysiCell
{
struct orientation_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        visit([](auto) { return "orientation"; }, "none", 3, Sharing::dense,
              [&](const Snapshot_Row& row, std::size_t component) {
                  return schema.snapshot.orientation(row.record)[component];
              });
    }
};

struct custom_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& packed = schema.snapshot.custom_data.values;
        const auto scalars = schema.custom.scalar_count();
        for (std::size_t i = 0; i < schema.layout.columns.size(); ++i)
        {
            const auto& column = schema.layout.columns[i];
            visit([&](auto) -> const auto& { return column.metadata.name; },
                  column.metadata.units, column.width, Sharing::projected,
                  [&](const Snapshot_Row& row, std::size_t component) -> double {
                      if (!packed.empty())
                          return packed[row.record * schema.layout.width + column.offset + component];
                      if (i < scalars)
                      {
                          if (i >= row.defaults.scalar_count()) throw std::logic_error("Missing custom scalar");
                          return row.defaults[i];
                      }
                      const auto vector = i - scalars;
                      if (vector >= row.defaults.vector_count() ||
                          row.defaults.vector_value(vector).size() != column.width)
                          throw std::logic_error("Invalid custom vector width");
                      return row.defaults.vector_value(vector)[component];
                  });
        }
    }
};
}
