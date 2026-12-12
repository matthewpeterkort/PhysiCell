# Rule-driven spheroid pilot

Use seeds 201–240, the same 33 CSV cell positions, six simulated hours, hourly snapshots, and 256 CUDA slots. Use the stock PhysiCell 1.14.2 engine via the matched input and snapshot adapter. Motility, division, spontaneous death, and a nutrient-to-apoptosis CBHG rule are enabled. The rule responds to nutrient depletion with a bounded apoptosis rate. Frozen seed range, parameters, and margins apply to the following run.

Compare the paired CUDA-minus-CPU mean differences. Resample the 40 matched seed pairs 50,000 times with bootstrap seed 20261212. The pilot passes the screen when every 90% interval lies strictly inside its fixed margin.

| Endpoint | Margin |
|---|---:|
| Live count at 360 min | 5 cells |
| Dead count at 360 min | 5 cells |
| Live count inside 32 µm of the initial center at 360 min | 5 cells |
| Median live-cell radius at 360 min | 2 µm |
| Mean nutrient averaged over 0–360 min | 0.02 |

These are engineering thresholds for the synthetic fixture. Report every endpoint, raw seed summaries, and timing with hourly snapshots.
