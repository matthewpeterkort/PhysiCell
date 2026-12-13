#pragma once

#include "contacts.cuh"
#include "extensions/registry.h"

#include <type_traits>
#include <utility>

namespace BioFVM::extensions
{
// A single module passes its rule directly. A multi-module build packs
// enabled flags and value types into one kernel argument, in catalog order.
template<class Model>
struct RuleSlot
{
    using Rule = decltype(std::declval<typename Model::Device>().phenotype);
    Rule rule{};
    bool active{};

    __device__ real apply(const PhenotypeCell& cell) const
    {
        if constexpr (std::is_same_v<Rule, NoPhenotype>)
            return 1;
        else
            return active ? rule(cell) : real(1);
    }
};

template<class... Models>
struct Rules : RuleSlot<Models>...
{
    __device__ real operator()(const PhenotypeCell& cell) const
    {
        real multiplier = 1;
        ((multiplier *= RuleSlot<Models>::apply(cell)), ...);
        return multiplier;
    }
};

template<class Catalog>
struct Bindings;

template<class... Models>
struct Bindings<Catalog<Models...>>
{
    std::tuple<std::optional<typename Models::Device>...> modules;

    explicit Bindings(const Configuration& config)
    {
        const auto attach = [](auto& device, const auto& model) {
            if (model)
                device.emplace(*model);
        };
        (attach(std::get<std::optional<typename Models::Device>>(modules),
                std::get<std::optional<Models>>(config.entries)), ...);
    }

    auto phenotype() const
    {
        if constexpr (sizeof...(Models) == 0)
            return NoPhenotype{};
        else if constexpr (sizeof...(Models) == 1)
            return std::get<0>(modules)->phenotype;
        else
        {
            const auto select = []<class Model>(const std::optional<typename Model::Device>& device) {
                return device ? RuleSlot<Model>{device->phenotype, true} : RuleSlot<Model>{};
            };
            return Rules<Models...>{
                select.template operator()<Models>(std::get<std::optional<typename Models::Device>>(modules))...};
        }
    }

    void contacts(const ContactPhase& phase) const
    {
        const auto run = [&](const auto& device) {
            if constexpr (requires { device->contacts(phase); })
                if (device)
                    device->contacts(phase);
        };
        std::apply([&](const auto&... entry) { (run(entry), ...); }, modules);
    }
};

struct Devices : Bindings<Installed>
{
    using Bindings::Bindings;
};
}
