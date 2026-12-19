# Inputs for offline regression tests

The exchange tests read the measured cells in [exchange_cells.json](exchange_cells.json). With the original workbooks present they also compare those cells and headers against the source sheets.

- The [GPMM workbook](https://doi.org/10.1111/acel.13595) supplies column P of Table S3 for HCT116. These five fluxes are processed Jain data. Count them once when assessing independent replication.
- The [Chang et al. workbook](https://doi.org/10.7554/eLife.107123) supplies sheet B, row 7 of Figure 3, supplement 1, source data 3. The six ratios cover three replicates per condition.

[wm983_predictions.csv](wm983_predictions.csv) contains eight **simulated** WM983 radius predictions from `output/tumor-biology/melanoma/predictions.csv` on Phoenix. The section tests compare the day 8 calibration and day 6 held-out conditions with [the original measurements](../../../examples/tumor_biology/melanoma_measurements.csv). Keep the failed held-out forecast when changing the simulator.
