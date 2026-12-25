#pragma once

#include <array>
#include <functional>
#include <iosfwd>
#include <string>
#include <string_view>

namespace PhysiCell
{

class Cell_Definitions;
class Signal_Behavior;
struct Initial_Cell_Loader;

void load_initial_cells_csv(const std::string& filename, const Signal_Behavior& signals,
                            const Cell_Definitions& definitions, const Initial_Cell_Loader& loader);

void load_initial_cells_csv(std::istream& file, const std::string& source, const Signal_Behavior& signals,
                            const Cell_Definitions& definitions, const Initial_Cell_Loader& loader);

void load_scheduled_positions_csv(const std::string& filename,
    const std::function<void(std::string_view, const std::array<double, 3>&)>& append,
    const std::function<void(std::string_view, double)>& measure,
    const std::function<void(std::size_t)>& reserve);

}
