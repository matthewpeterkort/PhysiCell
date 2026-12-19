# 6. Vascularization

[Plan index](README.md) · Reuses the field solver and [metabolic demand](metabolism.md).

**Question.** Given a measured map of perfused vessels, can we predict where the tissue becomes hypoxic?

## Configuration and state

Begin with a prescribed supply map. Later, a connected flow network can generate the same local exchange inputs. Keep the sources mutually exclusive for a given vessel.

```python
model = Model(..., vascular_supply=PerfusedVessels(
    geometry="vessels.csv",
    exchange=[VesselExchange(substrate="oxygen", blood_concentration=inlet,
                             permeability=oxygen_permeability)],
))
```

Supply belongs to the tissue. Vessels have geometry and exchange area. A perfused vessel has a blood concentration and a transfer coefficient. A connected network additionally owns node pressure, segment radius, flow and boundary conditions.

## Delivery

1. Map segments to voxel surface areas once. Reject invalid radii, missing substrates, inconsistent units, duplicate segment IDs and ambiguous overlap with prescribed exterior concentrations. A segmented lumen alone does not establish that it is perfused.
2. Add a finite, bidirectional source proportional to permeability, exchange area and the blood–tissue concentration difference. Apply it at a defined point in [transport](../../../src/simulation/population/transport.cpp), before cell uptake. Compute one bounded update per voxel and record net transferred amount. Preserve the current fixed-face semantics. This is different from clamping every vessel voxel to a fixed value.
3. Add a pressure-driven network only after validating static supply. Solve conservation at junctions, transport substrate along the flow direction and debit the blood compartment for tissue delivery. Handle disconnected components and zero flow explicitly. Compare a sparse GPU solve against a small independent CPU reference.
4. Add sprout, regress and reconnect events in a later stage. Rebuild affected exchange maps after topology changes. Persist segment IDs, topology, flow state and schedule position. Keep the field update on the GPU. Benchmark infrequent topology work before choosing its execution space.

## Acceptance

Test a closed system, one exchanging vessel, reversed gradients, overlapping segments, a symmetric bifurcation, zero flow and restart. Check oxygen balance including boundary supply, cell consumption and decay. Compare radial oxygen gradients against an analytical cylinder case and an independent measurement. [Oxygen sensing in a tumor–endothelial microfluidic system](https://www.sciencedirect.com/science/article/pii/S2666053925001146) provides one assay design. Use data from human material with known flow conditions for calibration.

Report error and cost as mesh spacing, vessel density and the interval between flow updates vary. A good fit to mean oxygen alone is insufficient if the hypoxic regions are misplaced.
