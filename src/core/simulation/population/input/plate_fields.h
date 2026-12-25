// Generated from src/python/physicell/schemas/plates-v1.schema.json. Run scripts/generate_config_fields.py to update.
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace PhysiCell::plate_fields
{
struct Field
{
    std::string_view name;
    std::string_view native_label;
};

inline constexpr std::string_view position = "position_um";
inline constexpr std::string_view cell_type = "cell_type";
inline constexpr std::size_t coordinate_count = 3;
inline constexpr std::string_view number_characters = "0123456789+-.eE";
inline constexpr std::array native_plate_fields{std::string_view{"enabled"}, std::string_view{"defaults"}, std::string_view{"cells"}};

inline constexpr std::array<Field, 15> scalars{{
    {"phase_index", "phase_index"},
    {"phase_elapsed_min", "phase_elapsed"},
    {"volume_um3", "volume"},
    {"motility_angle_rad", "motility_angle_rad"},
    {"plate_area_um2", "plate_area_um2"},
    {"plate_traction_pN", "plate_traction_pN"},
    {"plate_gap_um", "plate_gap_um"},
    {"plate_attached", "plate_attached"},
    {"replication_fraction", "replication_fraction"},
    {"dna_lesions", "dna_lesions"},
    {"chromosome_units", "chromosome_units"},
    {"unattached_units", "unattached_units"},
    {"merotelic_units", "merotelic_units"},
    {"dna_nucleotide_fmol", "dna_nucleotide_fmol"},
    {"dna_analog_fmol", "dna_analog_fmol"},
}};

inline constexpr std::array<Field, 3> groups{{
    {"pools_fmol", "pool_fmol."},
    {"lesions_by_class", "dna_lesions."},
    {"behaviors", ""},
}};
}
