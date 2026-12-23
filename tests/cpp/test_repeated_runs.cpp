#include "simulation/run/run.h"

#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

static void run_model(const char* model, const char* directory)
{
    PhysiCell::Run_Options options;
    options.output_directory = directory;
    options.snapshots = true;
    PhysiCell::run_simulation(model, options);
}

int main(int argc, char** argv)
{
    const bool pause = argc == 4 && std::string_view(argv[1]) == "--pause";
    const bool step = pause || (argc == 4 && std::string_view(argv[1]) == "--step");
    const bool recover = argc > 1 && std::string_view(argv[1]) == "--recover";
    const int first = recover ? 4 : step ? 2 : 1;
    if (argc < first + 2 || (argc - first) % 2 != 0)
        return 2;

    try
    {
        if (step)
        {
            PhysiCell::Run_Options options;
            options.output_directory = argv[3];
            options.snapshots = true;
            PhysiCell::Simulation simulation(argv[2], options);
            try
            {
                simulation.advance(std::numeric_limits<double>::infinity());
                return 4;
            }
            catch (const std::invalid_argument&)
            {
            }
            simulation.advance(0.0);
            if (simulation.time() != 0.0)
                return 5;
            simulation.advance(0.126);
            simulation.advance(0.25);
            if (simulation.time() != 0.25)
                return 6;
            simulation.advance(1.0);
            simulation.advance(2.875);
            if (pause)
            {
                const auto file = std::filesystem::path(argv[3]) / "state.pc";
                simulation.checkpoint(file);
                try
                {
                    simulation.restore(file);
                    return 9;
                }
                catch (const std::logic_error&)
                {
                    return 0;
                }
            }
            simulation.finish();
            if (simulation.time() != 4.125)
                return 7;
            try
            {
                simulation.advance(5.0);
                return 8;
            }
            catch (const std::logic_error&)
            {
                return 0;
            }
        }
        if (recover)
        {
            bool rejected = false;
            try
            {
                run_model(argv[2], argv[3]);
            }
            catch (const std::exception&)
            {
                rejected = true;
            }
            if (!rejected)
                return 3;
        }
        for (int i = first; i < argc; i += 2)
            run_model(argv[i], argv[i + 1]);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
