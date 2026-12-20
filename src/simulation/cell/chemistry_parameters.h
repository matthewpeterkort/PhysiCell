#pragma once

#include "simulation/precision.h"

#include <limits>

namespace BioFVM
{
inline constexpr unsigned int no_chemical_index = std::numeric_limits<unsigned int>::max();
inline constexpr unsigned int chemistry_species_limit = 32;
inline constexpr unsigned int chemistry_reaction_limit = 64;

enum class chemical_rate : unsigned char { constant, first_order, saturation };

struct chemical_species
{
    unsigned int column;
    bool membrane;
    real initial;
};

struct chemical_term
{
    unsigned int species;
    real coefficient;
};

struct chemical_reaction
{
    unsigned int first, products, end;
    unsigned int driver, inhibitor;
    chemical_rate law;
    real rate, half, inhibition_half;
};

struct replication_parameters
{
    unsigned int phase = no_chemical_index, exit_link = no_chemical_index;
    unsigned int nucleotide = no_chemical_index, analog = no_chemical_index;
    unsigned int death_model = 0;
    real target{}, rate{}, analog_weight{};
    real analog_stress{}, shortage_stress{}, repair{}, arrest{}, recovery{}, death_rate{};
    real initial_progress{}, initial_stress{};
};

struct chemical_profile
{
    unsigned int species_first{}, species_count{}, reaction_first{}, reaction_count{}, substeps{1};
    unsigned int flux_first = no_chemical_index;
    replication_parameters replication;
};

struct chemical_flux
{
    real rate{}, extent{};
};

}
