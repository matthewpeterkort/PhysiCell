# Extended tumor–immune example

This ports Model 4 from the [PhysiCell grammar samples](https://github.com/PhysiCell-Models/grammar_samples/tree/125f2062df5125469f7ef3083796d48a47b86026/user_projects/tumor_immune_extended). The example starts with 2,000 tumor cells in a disk and 400 cells of each of two immune types in a surrounding ring. It runs for five simulated days.

Download the pinned [settings XML](https://github.com/PhysiCell-Models/grammar_samples/blob/125f2062df5125469f7ef3083796d48a47b86026/user_projects/tumor_immune_extended/config/PhysiCell_settings.xml) and [rules CSV](https://github.com/PhysiCell-Models/grammar_samples/blob/125f2062df5125469f7ef3083796d48a47b86026/user_projects/tumor_immune_extended/config/cell_rules.csv). From the repository root, prepare the model and run it on a Linux CUDA host.

```sh
python3 -m examples.tumor_immune_extended.prepare /path/to/PhysiCell_settings.xml /path/to/cell_rules.csv
make -j8
./project_gpu --validate output/tumor_immune_extended/model.yaml
./project_gpu output/tumor_immune_extended/model.yaml
```

The converter preserves the rule table and generates the initial positions with Python's random stream. Positions and simulation trajectories can differ from the CPU example, which uses a different random stream. CUDA rules read contact counts from the previous mechanics pass.
