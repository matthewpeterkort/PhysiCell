# 5. Extracellular matrix

[Plan index](README.md) · Static input map with explicit cell guidance.

## Configuration and state

The tissue owns the matrix input; each cell type owns its response:

```python
model = Model(..., matrix=FiberMatrix(geometry="fibers.csv"))
cell.configure(matrix_response=ContactGuidance(strength=guidance))
```

`fibers.csv` uses `x,y,z,ux,uy,uz,alignment` at voxel centers in model coordinates. The axis is unoriented; alignment is in [0,1]. Omitted voxels are isotropic. `ContactGuidance(strength=...)` is in [0,1]; zero preserves the original motion path. Keep matrix fields separate from diffusing substrate lists.

## Ordering and lifecycle

1. Validate the input map against the mesh: finite values, unit/nonzero axis, alignment range and coordinate units. Convert microscopy coordinates once in the importer; static inputs are read once and are not mutated.
2. During mechanics, sample matrix state at the current cell position and blend the existing velocity toward the local axis while preserving speed. Keep speed, persistence, chemotaxis and guidance independently measurable; reversing an axis must preserve the response.
3. If density-dependent resistance or remodeling is added later, define its force law, boundary conditions, per-voxel update order, checkpointed dynamic state and output cadence separately from static inputs.

## Verification

Check rotation and axis-sign symmetry, isotropic and empty maps, boundary sampling, zero cell motility, velocity-speed preservation, guidance off/on equality and coupled motion. Time matrix sampling separately from any future remodeling work and repeat with two grid spacings to detect a preferred grid direction.
