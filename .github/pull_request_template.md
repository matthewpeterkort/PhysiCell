# What changed

Describe the model behavior, implementation or interface change and why it matters.

## Verification

- [ ] Listed the checks run and any skipped coverage.
- [ ] Updated user and contributor docs for changed behavior.
- [ ] For GPU changes under `src/simulation/`, `src/gpu/`, or `src/extensions/`, ran [the ARC GPU suite](../scripts/arc/check_gpu.sbatch) on the submitted source and pasted the final `GPU_CHECK` line below.

Include the selected slot width and suite mode. Explain any differences between the two precisions.

```text
GPU_CHECK job=… source=… exit=… mode=… slots=…
```
