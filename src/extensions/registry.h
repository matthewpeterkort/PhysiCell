#pragma once

#include "model.h"

#include <optional>
#include <tuple>

namespace BioFVM::extensions
{
template<class... Models>
struct Catalog
{
    std::tuple<std::optional<Models>...> entries;
};
}

// The build selects modules. Each entry is the same type in host and CUDA code.
#include "compiled_extensions.h"

namespace BioFVM::extensions
{
struct Configuration : Installed {};
}
