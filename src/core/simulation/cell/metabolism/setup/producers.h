#pragma once

#include "simulation/cell/model/phenotype.h"
#include "simulation/cell/metabolism/parameters.h"
#include "simulation/metabolic_columns.h"

#include <array>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace PhysiCell
{
enum class Release_Kind { lactate, acid, conversion, oxidation, count };
enum class Release_Phase { exchange, oxidation };
enum class Release_Source { uptake, consumption };
enum class Release_Validation { glycolysis, conversion, coupled_oxygen };

struct Producer_Traits
{
    Release_Kind kind;
    Release_Phase phase;
    Release_Validation validation;
    bool lactate_accounting;

    Release_Source source(const Metabolism& model, unsigned int substrate) const
    {
        return phase == Release_Phase::oxidation || model.has_membrane(substrate) ?
            Release_Source::consumption : Release_Source::uptake;
    }
};

inline constexpr std::array producer_traits{
    Producer_Traits{Release_Kind::lactate, Release_Phase::exchange, Release_Validation::glycolysis, true},
    Producer_Traits{Release_Kind::acid, Release_Phase::exchange, Release_Validation::glycolysis, false},
    Producer_Traits{Release_Kind::conversion, Release_Phase::exchange, Release_Validation::conversion, true},
    Producer_Traits{Release_Kind::oxidation, Release_Phase::oxidation, Release_Validation::coupled_oxygen, false},
};
static_assert([] {
    if (producer_traits.size() != static_cast<unsigned>(Release_Kind::count)) return false;
    for (unsigned i = 0; i < producer_traits.size(); ++i)
        if (producer_traits[i].kind != static_cast<Release_Kind>(i)) return false;
    return true;
}(), "Each release kind needs exactly one ordered producer trait");

// One table per cell definition. Every product is observable by rules.
struct Metabolic_Producer
{
    const Release_Kind kind;
    const unsigned int source, product;
    const Release_Source flux;
    const double yield, hypoxic_yield;

  private:
    friend std::map<unsigned int, Metabolic_Producer> metabolic_producers(const Metabolism&, const std::string&);
    Metabolic_Producer(const Producer_Traits& traits, const Metabolism& model, unsigned int substrate,
                       unsigned int output, double normal, double hypoxic)
        : kind(traits.kind), source(substrate), product(output), flux(traits.source(model, substrate)),
          yield(normal), hypoxic_yield(hypoxic) {}

  public:
    static BioFVM::product_release disabled() { return {0, 0, 0}; }
    const Producer_Traits& traits() const { return producer_traits.at(static_cast<unsigned>(kind)); }
    bool coupled() const { return traits().phase == Release_Phase::oxidation; }

    BioFVM::product_release exchange(std::span<const unsigned int> uptake,
                                      std::span<const unsigned int> consumption) const
    {
        if (coupled())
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
        return traits().lactate_accounting;
    }
};

using Metabolic_Producers = std::map<unsigned int, Metabolic_Producer>;

inline Metabolic_Producers metabolic_producers(const Metabolism& m, const std::string& cell)
{
    Metabolic_Producers result;
    const auto add = [&](Release_Kind kind, unsigned int source, unsigned int product, double yield, double hypoxic) {
        const auto& traits = producer_traits.at(static_cast<unsigned>(kind));
        const Metabolic_Producer producer{traits, m, source, product, yield, hypoxic};
        if (!producer.coupled() && m.oxidation && source == m.oxidation->substrate)
            throw std::invalid_argument("Metabolic release cannot use consumption published later by oxidation for " + cell);
        if (!result.emplace(product, producer).second)
            throw std::invalid_argument(kind == Release_Kind::oxidation ?
                "Oxidation product conflicts with another release product for " + cell :
                "Specify metabolic release only once per product and cell type for " + cell);
    };
    const auto collect = [&]<Release_Kind Kind> {
        if constexpr (Kind == Release_Kind::lactate)
        {
            if (const auto& g = m.glycolysis)
                add(Kind, g->glucose, g->lactate, g->lactate_per_glucose, g->hypoxic_lactate_per_glucose);
        }
        else if constexpr (Kind == Release_Kind::acid)
        {
            if (const auto& g = m.glycolysis; g && g->has_acid)
                add(Kind, g->glucose, g->acid, g->lactate_per_glucose * g->acid_per_lactate,
                    g->hypoxic_lactate_per_glucose * g->acid_per_lactate);
        }
        else if constexpr (Kind == Release_Kind::conversion)
        {
            for (const auto& c : m.conversions)
                add(Kind, c.substrate, c.product, c.yield_per_uptake, c.hypoxic_yield_per_uptake);
        }
        else if constexpr (Kind == Release_Kind::oxidation)
        {
            if (const auto& o = m.oxidation)
                add(Kind, o->substrate, o->product, o->product_per_substrate, o->product_per_substrate);
        }
        else static_assert(Kind != Kind, "Missing product and yield resolver");
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (collect.template operator()<producer_traits[I].kind>(), ...);
    }(std::make_index_sequence<producer_traits.size()>{});
    return result;
}
}
