# What changed

Describe the model behavior, implementation or interface change and why it matters.

## Verification

- [ ] Listed the checks run and any skipped coverage.
- [ ] Updated user and contributor docs for changed behavior.
- [ ] For changes under `src/core/simulation/` or `src/core/gpu/`, ran [the ARC GPU suite](../tools/arc/check_gpu.sbatch) on the submitted source and pasted the final `GPU_CHECK` line below.

Include the selected slot width and suite mode. Explain any differences between the two precisions.

```text
GPU_CHECK job=… source=… exit=… mode=… slots=…
```
