# 6. Vascularization

[Plan index](README.md) · Reuses the field solver and [metabolic demand](metabolism.md).

## Configuration and state

Use a prescribed supply map of straight perfused segments:

```python
model = Model(..., vascular_supply=PerfusedVessels(
    geometry="vessels.csv",
    exchange=[VesselExchange(substrate="oxygen", blood_concentration=inlet,
                             permeability=oxygen_permeability)],
))
```

`vessels.csv` uses `id,x0,y0,z0,x1,y1,z1,radius` in model coordinates and microns; ids are unique and radii positive. Each `VesselExchange` names one substrate, its blood concentration in substrate units and a positive permeability in micron/min. Keep prescribed vessel exchange and coupled fixed-face semantics distinct.

## Ordering and lifecycle

1. Map segments to voxel lateral surface areas once; distribute area across crossed voxels. Reject unknown substrates, duplicate segments, invalid geometry/units and conflicting exchange sources.
2. Apply a finite bidirectional exchange proportional to permeability × exchange area × (blood − tissue concentration) during transport before cell uptake. Compute one bounded update per voxel and record net transferred amount in existing field bookkeeping; fixed faces finalize afterward as configured.
3. A later pressure-driven network would need junction conservation, flow-direction transport, blood-compartment debit, disconnected/zero-flow handling and an independent CPU reference before GPU promotion. Sprout/regress/reconnect would additionally need topology state, exchange-map rebuild, segment IDs and checkpoint schedule.

## Verification

Test closed systems, one exchanging vessel, reversed gradients, overlapping segments, zero flow, restart, precision/GPU parity and oxygen budget including boundary supply, cell consumption and decay. Compare radial profiles against an analytical cylinder case and report error/cost as mesh spacing, vessel density and update interval vary.
