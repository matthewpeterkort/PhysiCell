# Glioblastoma model validation

The [executed notebook](../examples/glioblastoma/glioblastoma.ipynb) compares the CUDA model with [Li et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Tab1) for one tissue, PBT025. The default synthetic run supplies the timing benchmark and the tissue projections. Use the [reconstructed tissue](../examples/glioblastoma/README.md#reconstruct-the-mixed-tissue) for the paper comparison.

## Day-21 endpoint

The [published driver](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/main-cancer_immune_3D.cpp#L332-L410) counts tissue cells positive for at least one marker. A cell qualifies if EGFR is at least 45, IL-13Rα2 at least 55, or HER2 at least 40. The count includes dying cells until removal. For these schedules, tumor division is disabled.

Compute the percentage removed as `100 × (initial positive − remaining positive) / initial positive`. Compare the initial frame with the [numbered day-21 frame](../examples/glioblastoma/README.md#count-marker-positive-cells) at 30,240 minutes. The final file follows one diffusion step later.

| Schedule | Initial positive | Published mean remaining | CUDA mean remaining | Published reduction | CUDA reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simultaneous | 37,110 | 23,756.1 | 23,439.4 | 36.0% | 36.84% |
| Sequential | 37,110 | 28,469.7 | 27,704.1 | 23.3% | 25.35% |

Each mean covers ten runs. The [authors' workbook](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/tumor%20volume%20summary.xlsx) records the simultaneous and sequential counts in columns I and D, rows 2 through 11. The [CUDA trials](../examples/glioblastoma/results/pbt025.csv) use the same ten simulation seeds across both schedules and the spatial control. The paper's trials are independent of our seeds.

In the default synthetic run, 18,251 cells disappeared. Dividing by all 80,000 tissue cells gives 22.81%. Dividing by the 72,480 initially positive cells gives 25.18%. Both percentages describe the synthetic input alone.

## What the reconstruction preserves

The [generator](../examples/glioblastoma/pbt025.py) reads marker categories at 8,000 sites in the mixed panel of [Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Fig2). Each of ten layers has 3,711 positive sites. Among those, 2,847 express EGFR, 2,577 express IL-13Rα2, and 2,960 express HER2. These proportions match the [reported threshold frequencies](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/threshold%20test.xlsx) at the published precision. A cell can express several markers.

The [published loader](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L726-L773) reads per-site measurements from a local file. We could not locate that file in the public release. Our generator estimates strengths within the published threshold bins and uses the example's 300 central injection sites. The [authors' instructions](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/README.md) call for editing injection locations in the source. Their exact PBT025 coordinates remain unknown.

Shuffling the intact marker profiles across sites lowered mean removal to 16.17% with simultaneous dosing. Removal fell in all ten pairs. The difference of 20.67 percentage points measures the effect of spatial arrangement for these two maps. The ten seeds vary simulation draws on a fixed map.

## CPU and CUDA checks

On identical reconstructed inputs, the authors' CPU callbacks averaged 312.3 cells marked dead at two simulated hours. CUDA averaged 300.9. No positive cells had yet left either simulation. The [trial columns](../examples/glioblastoma/results/pbt025.csv) separate these early deaths from day-21 remaining counts.

The [published docking callback](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L1299-L1414) searches the current mechanics voxel. It stops at the first eligible target even when the draw fails. The [CUDA extension](../extensions/glioblastoma/contacts.cuh) follows that rule. Eligibility requires a marker level strictly above the cutoff. The day-21 counter includes equality.

The [example configuration](../examples/glioblastoma/model.yaml) sets the spring break distance to 18 µm. The [CPU callback](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L1652-L1672) caches a distance derived from its first caller. Random streams, precision, and event ordering also differ. A matched 21-day CPU ensemble and prespecified equivalence bounds remain [open work](TODO.md#glioblastoma-validation).

## Implementation checks

- [Field tests](../tests/test_diffusion_cuda.cpp) exercise fixed concentrations alongside zero-flux boundaries. [Peer tests](../tests/test_multi_gpu.py) cover fixed fields and scheduled insertion on multiple GPUs.
- [Restart tests](../tests/test_checkpoint.py) cover dose order, page crossings, and insertion at the horizon. [Extension tests](../tests/test_glioblastoma.py) cover oxygen response, failed docking, competing contacts, movement, exchange timing, and restart with live attachments.
- [Input tests](../tests/test_glioblastoma_example.py) check synthetic input hashes, reconstructed marker counts, and dose schedules. The [performance comparison](../examples/glioblastoma/README.md#performance) distinguishes measured process times from CPU projections.
