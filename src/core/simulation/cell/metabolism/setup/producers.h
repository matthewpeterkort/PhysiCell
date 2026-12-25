#pragma once

#include "simulation/cell/model/phenotype.h"
#include "simulation/cell/metabolism/parameters.h"
#include "simulation/metabolic_columns.h"

#include <map>
#include <span>
#include <stdexcept>
#include <string>

namespace PhysiCell
{
enum class Release_Kind { lactate, acid, conversion, oxidation };
enum class Release_Phase { exchange, oxidation };
enum class Release_Source { uptake, consumption };

// One table per cell definition. Every product is observable by rules.
struct Metabolic_Producer
{
    Release_Kind kind;
    unsigned int source, product;
    Release_Source flux;
    Release_Phase phase;
    double yield, hypoxic_yield;

    BioFVM::product_release exchange(std::span<const unsigned int> uptake,
                                      std::span<const unsigned int> consumption) const
    {
        if (phase != Release_Phase::exchange)
            throw std::logic_error("Oxidation releases require coupled oxygen allocation");
        const auto columns = flux == Release_Source::consumption ? consumption : uptake;
        if (source >= columns.size() || columns[source] == BioFVM::no_metabolic_column)
            throw std::invalid_argument("Missing realized release source");
        if (yield > BioFVM::largest_real || hypoxic_yield > BioFVM::largest_real)
            throw std::invalid_argument("Unrepresentable metabolic release yield");
        return {columns[source], BioFVM::real(yield), BioFVM::real(hypoxic_yield)};
    }

    bool accounts_for_lactate() const
    {
        return kind == Release_Kind::lactate || kind == Release_Kind::conversion;
    }
};

using Metabolic_Producers = std::map<unsigned int, Metabolic_Producer>;

inline Metabolic_Producers metabolic_producers(const Metabolism& m, const std::string& cell)
{
    Metabolic_Producers result;
    const auto add = [&](Release_Kind kind, unsigned int source, unsigned int product, double yield, double hypoxic) {
        const auto phase = kind == Release_Kind::oxidation ? Release_Phase::oxidation : Release_Phase::exchange;
        const auto flux = m.has_membrane(source) ? Release_Source::consumption : Release_Source::uptake;
        if (phase == Release_Phase::exchange && m.oxidation && source == m.oxidation->substrate)
            throw std::invalid_argument("Metabolic release cannot use consumption published later by oxidation for " + cell);
        if (!result.emplace(product, Metabolic_Producer{kind, source, product, flux, phase, yield, hypoxic}).second)
            throw std::invalid_argument(kind == Release_Kind::oxidation ?
                "Oxidation product conflicts with another release product for " + cell :
                "Specify metabolic release only once per product and cell type for " + cell);
    };
    if (const auto& g = m.glycolysis)
    {
        add(Release_Kind::lactate, g->glucose, g->lactate, g->lactate_per_glucose, g->hypoxic_lactate_per_glucose);
        if (g->has_acid)
            add(Release_Kind::acid, g->glucose, g->acid, g->lactate_per_glucose * g->acid_per_lactate,
                g->hypoxic_lactate_per_glucose * g->acid_per_lactate);
    }
    for (const auto& c : m.conversions)
        add(Release_Kind::conversion, c.substrate, c.product, c.yield_per_uptake, c.hypoxic_yield_per_uptake);
    if (const auto& o = m.oxidation)
        add(Release_Kind::oxidation, o->substrate, o->product, o->product_per_substrate, o->product_per_substrate);
    return result;
}
}
