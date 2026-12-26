#pragma once

#include "simulation/population/setup_data.h"
#include "simulation/primitives/allocation/workspace.h"

#include <algorithm>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace PhysiCell
{
// These quantities are available after native packing and before allocating device storage.
struct Chemistry_Layout
{
    std::size_t table_bytes{}, pool_bytes{}, flux_bytes{}, row_scalars{}, redistributing{};

    std::string profiles;

    static std::size_t bytes(std::size_t count, std::size_t width)
    {
        if (width && count > std::numeric_limits<std::size_t>::max() / width)
            throw std::length_error("Chemistry storage overflows size_t");
        return count * width;
    }

    explicit Chemistry_Layout(const BioFVM::chemistry_program& program)
    {
        const auto include = [this](const auto& records) {
            const auto size = bytes(records.size(), sizeof(records.front()));
            if (size > std::numeric_limits<std::size_t>::max() - table_bytes)
                throw std::length_error("Chemistry table bytes overflow size_t");
            table_bytes += size;
        };
        include(program.profiles);
        include(program.species);
        include(program.reactions());
        include(program.terms());
        include(program.regulators);
        include(program.partition_shares);
        include(program.lesion_classes);
        include(program.repairs);
        include(program.chromatin.loci);
        pool_bytes = bytes(program.pool_names.size(), sizeof(BioFVM::real));
        flux_bytes = bytes(program.flux_names().size(), sizeof(BioFVM::chemical_flux));
        std::ostringstream rows;
        std::size_t type = 0;
        for (const auto& profile : program.profiles)
        {
            row_scalars = std::max(row_scalars, BioFVM::primitives::chemical_workspace::width(profile));
            using BioFVM::primitives::AllocationPolicy;
            redistributing += profile.allocation != AllocationPolicy::proportional;
            if (type) rows << ',';
            rows << "{\"type\":" << type++ << ",\"allocation\":\""
                 << (profile.allocation == AllocationPolicy::proportional ? "proportional" :
                     profile.allocation == AllocationPolicy::mixed ? "mixed" : "redistribute")
                 << "\",\"counted\":" << profile.synthesis.counted;
            if (profile.synthesis.enabled())
                rows << ",\"energy\":" << profile.synthesis.energy << ",\"spent\":" << profile.synthesis.spent
                     << ",\"coupled\":" << profile.synthesis.coupled();
            if (profile.synthesis.translates())
                rows << ",\"amino\":" << profile.synthesis.amino;
            rows << ",\"consumers\":[";
            for (unsigned int r = 0; r < profile.reaction_count; ++r)
            {
                const auto& reaction = program.reactions()[profile.reaction_first + r];
                if (r) rows << ',';
                rows << "{\"redistribute\":" << reaction.redistribute << ",\"reactants\":[";
                for (auto j = reaction.first; j < reaction.products; ++j)
                    rows << (j == reaction.first ? "" : ",") << program.terms()[j].species.value;
                rows << "]}";
            }
            rows << "]}";
        }
        profiles = rows.str();
    }

    void report(std::ostream& out, std::size_t capacity) const
    {
        const auto pools = bytes(capacity, pool_bytes);
        const auto fluxes = bytes(capacity, flux_bytes);
        out << "Chemistry layout {\"capacity\":" << capacity
            << ",\"scalar_bytes\":" << sizeof(BioFVM::real)
            << ",\"table_bytes\":" << table_bytes
            << ",\"pool_bytes\":" << pools << ",\"flux_bytes\":" << fluxes
            << ",\"largest_workspace_scalars\":" << row_scalars
            << ",\"local_limit\":" << BioFVM::primitives::chemical_workspace::local_values
            << ",\"redistributing_profiles\":" << redistributing
            << ",\"profiles\":[" << profiles << "]}\n";
    }
};
}
