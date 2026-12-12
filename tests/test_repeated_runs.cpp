#include "engine/run.h"

#include <exception>
#include <iostream>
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
    const bool recover = argc > 1 && std::string_view(argv[1]) == "--recover";
    const int first = recover ? 4 : 1;
    if (argc < first + 2 || (argc - first) % 2 != 0)
        return 2;

    try
    {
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
