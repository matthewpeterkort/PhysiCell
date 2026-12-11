"""Prepare the upstream checkout and effective benchmark XMLs."""
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

source, bundle, results = map(Path, sys.argv[1:])
module = source / "core/PhysiCell_cell_container.cpp"
text = module.read_text()
secretion = "// secretions and uptakes. Syncing with BioFVM is automated."
start = text.index(secretion)
pragma = text.index("#pragma omp parallel for", start)
end = pragma + len("#pragma omp parallel for")
assert text.index("phenotype.secretion.advance", end) < text.index("#pragma omp parallel for", end)
module.write_text(text[:pragma] + "// Apply shared-voxel sources in stable cell order." + text[end:])
shutil.copyfile(bundle / "main.cpp", source / "main.cpp")

for name, edge, per_type in (("preflight", 1020, 300000), ("run", 4680, 30000000)):
    config = ET.parse(bundle / "scale_a100_90m.xml")
    for axis in "xyz":
        config.find(f"domain/{axis}_max").text = str(edge)
    config.find("parallel/omp_num_threads").text = os.environ["SLURM_CPUS_PER_TASK"]
    config.find("user_parameters/number_of_cells").text = str(per_type)
    config.find("save/folder").text = f"output/{name}"
    config.write(results / f"{name}.xml", encoding="utf-8")
