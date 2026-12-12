"""Prepare the pinned upstream checkout for the CPU benchmark."""
import shutil
import sys
from pathlib import Path

source, bundle = map(Path, sys.argv[1:])
module = source / "core/PhysiCell_cell_container.cpp"
text = module.read_text()
secretion = "// secretions and uptakes. Syncing with BioFVM is automated."
start = text.index(secretion)
pragma = text.index("#pragma omp parallel for", start)
end = pragma + len("#pragma omp parallel for")
assert text.index("phenotype.secretion.advance", end) < text.index("#pragma omp parallel for", end)
module.write_text(text[:pragma] + "// Apply shared-voxel sources in stable cell order." + text[end:])
shutil.copyfile(bundle / "main.cpp", source / "main.cpp")
