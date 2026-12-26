# Glioblastoma model validation

This page records results from the retired compiled model. For the original model and engine, use [the archived revision](https://github.com/matthewpeterkort/PhysiCell/tree/7cffbe190729821be9cd7bc2e7affdc9510ece44). The current YAML demo uses built-in attacks and different death rules.

The [archived notebook](https://github.com/matthewpeterkort/PhysiCell/blob/7c0d5602a5cbb17919d35ffb86dec6d6cb85df7a/examples/glioblastoma/glioblastoma.ipynb) compares the CUDA model with [Li et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Tab1) for one tissue, PBT025. The tissue projections use the archived 21.5 µm synthetic demo. The timing benchmarks use the same synthetic input at an 18 µm spring break distance. Use the [reconstructed tissue](../examples/glioblastoma/README.md#reconstruct-the-mixed-tissue) for the paper comparison.

## Day-21 endpoint

The [published driver](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/main-cancer_immune_3D.cpp#L332-L410) counts tissue cells positive for at least one marker. A cell qualifies if EGFR is at least 45, IL-13Rα2 at least 55, or HER2 at least 40. The count includes dying cells until removal. For these schedules, tumor division is disabled.

Compute the percentage removed as `100 × (initial positive − remaining positive) / initial positive`. Compare the initial frame with the [numbered day-21 frame](../examples/glioblastoma/README.md#count-marker-positive-cells) at 30,240 minutes. The final file follows one diffusion step later.

| Schedule | Initial positive | Published mean remaining | CUDA mean remaining | Published reduction | CUDA reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simultaneous | 37,110 | 23,756.1 | 23,439.4 | 36.0% | 36.84% |
| Sequential | 37,110 | 28,469.7 | 27,704.1 | 23.3% | 25.35% |

Each mean covers ten runs. The [authors' workbook](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/tumor%20volume%20summary.xlsx) records the simultaneous and sequential counts in columns I and D, rows 2 through 11. The [CUDA trials](../examples/glioblastoma/results/pbt025.csv) use the same ten simulation seeds across both schedules and the spatial control, with an 18 µm break distance. The paper's trials are independent of our seeds.

In the 21.5 µm synthetic demo, 18,010 cells disappeared. Dividing by all 80,000 tissue cells gives 22.51%. Dividing by the 72,480 initially positive cells gives 24.85%. Both percentages describe the synthetic input alone.

## What the reconstruction preserves

The [generator](../tests/python/glioblastoma_inputs.py) reads marker categories at 8,000 sites in the mixed panel of [Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873299/#Fig2). Each of ten layers has 3,711 positive sites. Among those, 2,847 express EGFR, 2,577 express IL-13Rα2, and 2,960 express HER2. These proportions match the [reported threshold frequencies](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/threshold%20test.xlsx) at the published precision. A cell can express several markers.

The [published loader](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L726-L773) reads per-site measurements from a local file. We could not locate that file in the public release. Our generator estimates strengths within the published threshold bins and uses the example's 300 central injection sites. The [authors' instructions](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/README.md) call for editing injection locations in the source. Their exact PBT025 coordinates remain unknown.

Shuffling the intact marker profiles across sites lowered mean removal to 16.17% with simultaneous dosing. Removal fell in all ten pairs. The difference of 20.67 percentage points measures the effect of spatial arrangement for these two maps. The ten seeds vary simulation draws on a fixed map.

## CPU and CUDA checks

On identical reconstructed inputs, the authors' CPU callbacks averaged 312.3 cells marked dead at two simulated hours (sample SD 8.1). CUDA averaged 300.9 (sample SD 12.9). The CPU minus CUDA difference was 11.4 cells across ten runs per engine (Welch 95% CI 1.2–21.6 cells, two-sided p = 0.031). The engines use separate random streams, so the comparison treats the samples as independent. No positive cells had yet left either simulation. The [trial columns](../examples/glioblastoma/results/pbt025.csv) separate these early deaths from day-21 remaining counts.

The [published docking callback](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L1299-L1414) searches the current mechanics voxel. It stops at the first eligible target even when the draw fails. The [CUDA extension](https://github.com/matthewpeterkort/PhysiCell/blob/7cffbe190729821be9cd7bc2e7affdc9510ece44/extensions/glioblastoma/contacts.h) follows that rule. Eligibility requires a marker level strictly above the cutoff. The day-21 counter includes equality.

The [archived demo configuration](https://github.com/matthewpeterkort/PhysiCell/blob/7cffbe190729821be9cd7bc2e7affdc9510ece44/examples/glioblastoma/model.yaml) set `extensions.glioblastoma.break_distance` to 21.5 µm. This rounds 21.4826974547 µm, the cached distance measured when a tumor initialized the callback in all 12 short CPU probes on ARC (job 11682761). The cutoff cached in the paper's original runs is unknown. The archived CUDA trials used 18 µm. Changing only their break distance to the probed value raised the ten-seed two-hour mean from 300.9 to 301.8 (jobs 11682760 and 11682764). Individual changes ranged from −24 to +18 deaths. The maximum distance for a new attachment was 18 µm in both configurations. [Published CPU callback](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/custom_modules/cancer_immune_3D.cpp#L1652-L1672) · [Paper methods](https://www.nature.com/articles/s41540-025-00642-7#Sec7)

The published CPU engine runs the custom callbacks in an OpenMP loop. CUDA uses the earliest lethal actor slot to decide which arrivals see a live target, then commits spring edits in slot order. Both engines append arrivals to each mechanics voxel and move the last occupant into a departing occupant's place. Comparing target order therefore requires checking which cells changed voxels and when, as well as which targets were alive when each actor searched. [Published CPU loop and voxel updates](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/core/PhysiCell_cell_container.cpp#L205-L337) · [CUDA contact passes](https://github.com/matthewpeterkort/PhysiCell/blob/7cffbe190729821be9cd7bc2e7affdc9510ece44/extensions/glioblastoma/contacts.h) · [Voxel membership updates](../src/core/simulation/spatial/bin_membership.h)

The CPU reference also draws from a process-wide mutable random generator without synchronization, including during parallel motility updates. A seed specifies the initial generator state. In a multithreaded run the thread interleaving can change the draws and race on that state. A one-thread CPU run removes this source of variation for a diagnostic comparison. [Published CPU random generator](https://github.com/tony1747/Physicell_Project/blob/ad79b80264541862905fd8916fea85349151ecdf/core/PhysiCell_utilities.cpp#L76-L111)

In 30 instrumented reruns per configuration, the CPU averaged 304.5 deaths against 302.5 for FP32 at 18 µm (CPU minus CUDA 95% CI −3.1 to +7.1 cells). On the 20 new seeds, the gap was 0.6 deaths (95% CI −5.5 to +6.7). The original 11.4-cell gap did not reproduce.

The longer break distance reduced FP32 stretch detachments from 101.1 to 47.6 per run, increased successful killing draws from 436.0 to 455.8, and raised mean deaths to 305.0. FP64 changed the mean by −0.8 cells at 18 µm (paired 95% CI −2.2 to +0.5) and by +0.4 cells at 21.4827 µm (paired 95% CI −0.7 to +1.5). Successful killing draws can include a tumor already marked dead. The CPU stretch counter counts break requests from either endpoint. The bond balance differed from the observed active bond count by one on a single seed. [Per-trial contact counts](../examples/glioblastoma/results/pbt025-contacts.csv) (ARC jobs 11683715, 11683719, and 11683720).

The day-21 paper comparison uses reconstructed inputs and independent published trials. A matched 21-day CPU ensemble with prespecified equivalence bounds would be needed to assess agreement over the full run.

## Implementation checks

- [Field tests](../tests/cpp/test_diffusion.cpp) exercise fixed concentrations alongside zero-flux boundaries. [Peer tests](../tests/python/integration/test_multi_gpu.py) cover fixed fields and scheduled insertion on multiple GPUs.
- [Restart tests](../tests/python/integration/test_checkpoint.py) cover dose order, page crossings, and insertion at the horizon. [Extension tests](https://github.com/matthewpeterkort/PhysiCell/blob/7cffbe190729821be9cd7bc2e7affdc9510ece44/tests/python/integration/test_glioblastoma.py) cover oxygen response, failed docking, competing contacts, movement, exchange timing, and restart with live attachments.
- [Input tests](../tests/python/tools/test_glioblastoma_example.py) check synthetic input hashes, reconstructed marker counts, and dose schedules. The [performance comparison](../examples/glioblastoma/README.md#performance) distinguishes measured process times from CPU projections.
