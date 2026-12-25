"""Generated from src/python/physicell/schemas/plates-v1.schema.json. Run scripts/generate_config_fields.py to update."""

POSITION_FIELD = "position_um"
CELL_TYPE_FIELD = "cell_type"
COORDINATE_COUNT = 3
NUMBER_PATTERN = "^[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
SCALAR_FIELDS = {
    "phase_index": "phase_index",
    "phase_elapsed_min": "phase_elapsed",
    "volume_um3": "volume",
    "motility_angle_rad": "motility_angle_rad",
    "plate_area_um2": "plate_area_um2",
    "plate_traction_pN": "plate_traction_pN",
    "plate_gap_um": "plate_gap_um",
    "plate_attached": "plate_attached",
    "replication_fraction": "replication_fraction",
    "dna_lesions": "dna_lesions",
    "chromosome_units": "chromosome_units",
    "unattached_units": "unattached_units",
    "merotelic_units": "merotelic_units",
    "dna_nucleotide_fmol": "dna_nucleotide_fmol",
    "dna_analog_fmol": "dna_analog_fmol"
}
GROUP_FIELDS = {
    "pools_fmol": "pool_fmol.",
    "lesions_by_class": "dna_lesions.",
    "behaviors": ""
}
NATIVE_PLATE_FIELDS = ("enabled", "defaults", "cells")
