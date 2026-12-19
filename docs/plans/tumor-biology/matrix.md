# 5. Extracellular matrix

[Plan index](README.md) · Start with an independently measured matrix.

**Question.** Does a measured collagen pattern predict the direction and extent of invasion from a human tumor spheroid?

## Configuration and state

The tissue owns the matrix. Each cell type owns its response. The sketch uses an input map with explicit spacing, origin, physical units and coordinate transformation.

```python
model = Model(..., matrix=FiberMatrix(geometry="fibers.csv"))
tumor.configure(matrix_response=ContactGuidance(strength=guidance))
```

The first version has one axis and alignment strength per voxel. A later remodeling model can use a density field and an orientation tensor. A fiber has an axis. Reversing its direction must produce the same response. A zero-alignment voxel is isotropic. Keep structural quantities separate from the diffusing substrate list.

## Delivery

1. Validate the input map against the mesh. Check nonnegative density, finite values and valid tensor eigenvalues. Convert microscopy coordinates once in the importer. Test map transforms with fiducials. Start with synthetic aligned and isotropic maps.
2. Sample matrix state at the current cell position during [mechanics](../../../src/simulation/population/mechanics/advance.cpp). Bias the existing direction toward the local fiber axis. Keep speed, persistence, chemotaxis and matrix guidance independently measurable. A zero-strength response takes the current motion path.
3. Introduce density-dependent resistance only after direction is validated. Measure stiffness independently. Do not infer elastic modulus directly from collagen stain intensity. A matrix that bears load needs a force law and boundary conditions.
4. For remodeling, reduce cell deposition and degradation by voxel in stable order, then publish the next matrix state. Checkpoint changed fields. Save static input fingerprints once and output dynamic maps at the configured cadence. Defer explicit fiber segments until a grid fails to reproduce a measured behavior.

## Acceptance

Check rotation and sign symmetry, isotropic and empty maps, boundary sampling, zero cell motility, nonnegative density and conservation of deposited material. Compare invasion depth, trajectory alignment and persistence in held-out orientations. Use [the oriented collagen assay](https://pmc.ncbi.nlm.nih.gov/articles/PMC8887745/) as an experimental design reference and [PhysiMeSS](https://pmc.ncbi.nlm.nih.gov/articles/PMC11500100/) as a discrete-fiber comparison. Require a human-cell dataset before fitting.

Time matrix sampling separately from remodeling. Report memory per voxel and repeat with two grid spacings to detect a preferred grid direction.
