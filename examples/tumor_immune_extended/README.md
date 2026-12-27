# Extended tumor–immune example

The [Python model](model.py) and [YAML model](model.yaml) describe the same five-day experiment. Both use seven cell types, four substrates and 23 behavioral rules adapted from Model 4 in the [PhysiCell grammar samples](https://github.com/PhysiCell-Models/grammar_samples/tree/125f2062df5125469f7ef3083796d48a47b86026/user_projects/tumor_immune_extended).

## Starting tissue and scheduled arrivals

The model fills a 61 × 61 lattice from the center outward at 18 µm spacing. It places 2,000 tumor cells first, then 400 M0 macrophages and 400 naive T cells. At 1,440 minutes, 100 CD8 T cells enter from the left. At 2,880 minutes, another 100 enter from the right. Each arrival fills a 4 × 25 lattice. Neither file needs a coordinate table.

In Python, start with `build_model()`. The `initial` and `insertions` sections use the same fields in both files. The Python model constructs the inputs directly with `physicell_api`.

## Validate and run

With the Python package, pytest and the host C++ toolchain installed, compare the complete FlatBuffers inputs from the repository root.

```sh
make check-example-pairs
```

On a GPU host with the matching Python backend, run `python examples/tumor_immune_extended/model.py`. It writes snapshots every 30 simulated minutes to `output/tumor-immune-python`. To run the YAML with the CUDA CLI, use the following commands. The YAML save folder is `output/tumor-immune`.

```sh
make -j8
./project_gpu --validate examples/tumor_immune_extended/model.yaml
./project_gpu examples/tumor_immune_extended/model.yaml
```

## Original disk and ring geometry

The paired example replaces the previous YAML’s fixed coordinates and adds two CD8 arrivals. To generate the upstream disk and ring experiment without those arrivals, download the pinned [settings XML](https://github.com/PhysiCell-Models/grammar_samples/blob/125f2062df5125469f7ef3083796d48a47b86026/user_projects/tumor_immune_extended/config/PhysiCell_settings.xml) and [rules CSV](https://github.com/PhysiCell-Models/grammar_samples/blob/125f2062df5125469f7ef3083796d48a47b86026/user_projects/tumor_immune_extended/config/cell_rules.csv). From the repository root, run the converter.

```sh
python3 -m tools.models.convert_tumor_immune_extended /path/to/PhysiCell_settings.xml /path/to/cell_rules.csv
```

The converter preserves rule order, writes canonical identifiers to both CSVs, and generates the initial positions with Python's random stream. Positions and simulation trajectories can differ from the CPU example, which uses a different random stream. CUDA rules read contact counts from the previous mechanics pass.

## Reproduce the Figure 4 comparison

Figure 4B–D uses the base tumor–immune model and Figure 4F–H uses the extended model. We used the published [grammar samples v2.0.1](https://github.com/PhysiCell-Models/grammar_samples/tree/v2.0.1/user_projects) for both models. The base model starts from the release's `cells.csv`. The extended model has a C++ tissue initializer that places cells in the disk and ring. [Published Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13012569/figure/F4/)

From the CUDA repository root, download the release inputs and prepare both YAML files.

```sh
repo=$PWD
run_root="$repo/output/figure4"
upstream=https://raw.githubusercontent.com/PhysiCell-Models/grammar_samples/v2.0.1/user_projects
mkdir -p "$run_root/base/config" "$run_root/extended-input"
for file in PhysiCell_settings.xml cell_rules.csv cells.csv; do
    curl -fsSL "$upstream/tumor_immune_base/config/$file" -o "$run_root/base/config/$file"
done
for file in PhysiCell_settings.xml cell_rules.csv; do
    curl -fsSL "$upstream/tumor_immune_extended/config/$file" -o "$run_root/extended-input/$file"
done
python3 tools/models/convert_model_xml.py "$run_root/base/config/PhysiCell_settings.xml" "$run_root/base/model.yaml" \
    --input-root "$run_root/base"
python3 -m tools.models.convert_tumor_immune_extended "$run_root/extended-input/PhysiCell_settings.xml" \
    "$run_root/extended-input/cell_rules.csv" --output "$run_root/extended"
```

Run inside a Linux allocation with one NVIDIA A40. On ARC, source `tools/arc/environment.sh` inside the allocation before building. The converter resolves the base model's input CSV paths from the base project directory.

```sh
make -j8 project_gpu PRECISION=fp32 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_86"
(
    cd "$run_root/base"
    "$repo/project_gpu" model.yaml --gpus 1 --capacity 30000 --snapshots on --run-dir "$run_root/base-run"
)
./project_gpu "$run_root/extended/model.yaml" --gpus 1 --capacity 30000 --snapshots on \
    --run-dir "$run_root/extended-run"
```

### Match the upstream starting positions

For the four-seed comparison, we exported the 2,800 initial cells from upstream PhysiCell at seed `0` and used the same positions for all four CUDA runs. In a separate checkout of the grammar samples at `v2.0.1`, run `make load PROJ=tumor_immune_extended`. To export the coordinates, add the following immediately after `setup_tissue()` in the loaded `main.cpp`. The snippet uses `<fstream>` and `<iomanip>`. Build with `make -j8` and run `./project` from that checkout.

```cpp
std::ofstream positions("initial-cells.csv");
positions << std::setprecision(17) << "x,y,z,type\n";
for (const auto* cell : *all_cells)
    positions << cell->position[0] << ',' << cell->position[1] << ','
              << cell->position[2] << ',' << cell->type_name << '\n';
positions.flush();
return positions ? 0 : 1;
```

Copy `initial-cells.csv` over the generated `extended/cells.csv`. Use `options.seed` values `0`, `1`, `2` and `3` in the prepared YAML, with a separate `--run-dir` for each seed. Keep the CSV fixed. The seed changes the CUDA event draws. Use `initial.json`, the numbered snapshots and `final.json` with the [Python snapshot reader](../../docs/user-guide.md#read-saved-cells-and-fields) to count cells by type and death state.

### ARC results

All runs reached 7,200 simulated minutes with snapshots enabled. Times are simulation-loop wall times from `run.json`, including snapshot writes. They exclude build, queue and initialization time. Measurements use one A40 and engine commit `3d32ef0`.

| Model and initial positions | Precision | Seeds | Simulation wall time | Day-five live tumor cells |
| --- | --- | --- | ---: | ---: |
| Base, released cell CSV | FP32 | 0 | 96 s | 163 |
| Extended, Python-generated positions | FP32 | 0 | 107 s | 949 |
| Extended, upstream-exported positions | FP32 | 0–3 | 109–117 s | 1,137–1,370 |
| Extended, upstream-exported positions | FP64 | 0 | 210 s | 1,090 |

The base and Python-seeded extended runs shared ARC job `11695463`, which took 4m 05s including the build. The upstream-position FP32 runs used jobs `11695486` and `11695550`. The FP64 run used `11695540`.

With upstream positions, the four FP32 runs averaged 1,245 live tumor cells at day five, compared with approximately 1,300–1,350 on the published extended count curve. The CUDA extended runs ended with 27–45 active and 304–355 exhausted CD8 cells. The plotted endpoints are roughly 30–40 active and 340 exhausted cells. The base run ended with 163 live tumor cells, or 223 including dead tumor cells, compared with about 400–450 on the published curve. The base caption does not specify a live-only count. This comparison covers the population curves and endpoints. Substrate levels around CD8 cells and spatial panels were not verified. [Published Figure 4 image](https://pmc-oa-opendata.s3.amazonaws.com/PMC13012569.1/nihms-2100468-f0004.jpg)
