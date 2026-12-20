# Tissue feature map

Use the [settings reference](../../settings-reference.md) for parameter names and units. These checks exercise the mathematical behavior under user-supplied inputs.

| Feature | Inputs and state | Coupled check |
| --- | --- | --- |
| [Uptake and release](metabolism.md) | Michaelis–Menten rates, product fields, molar yields | Competing cells share finite supply. Release follows realized uptake. |
| [Membrane exchange](../../settings-reference.md#reversible-membrane-exchange) | Inward and outward transfer coefficients, intracellular amounts, optional release and transfer fractions | Check closed-system balance, volume changes, division and ingestion. |
| [Growth](growth.md) | Nutrient concentration or uptake, pressure, half-responses and powers | Hold cycle rates fixed and vary one input at a time. |
| [Adaptation](adaptation.md) | Oxygen field, threshold, induction and recovery times, memory | Switch the boundary and compare uninterrupted and resumed trajectories. |
| [Lineage](evolution.md) | Stable identifiers and division events | Relocation preserves a survivor's identity. |
| [Matrix](matrix.md) | Fiber axes, alignment and directional response | Check the velocity response with and without guidance. |
| [Supply](vascularization.md) | Vessel geometry, blood concentrations and permeability | Compare delivery, depletion and growth in the same tissue. |

## Code

[Python controls](../../../python/physicell/biology.py) and [native configuration](../../../src/config/cell/metabolism.cpp) define inputs. [Program preparation](../../../src/engine/metabolism.cpp) resolves fields and rates. [Shared equations](../../../src/simulation/cell/metabolism.h) compute exchange. [Flux storage](../../../src/simulation/population/phenotype/metabolic_fluxes.h) exposes cell-local results to other phases.

The [metabolism cases](../../../examples/metabolism/README.md) isolate exchange. The [coupled tissue example](../../../examples/tumor_biology/README.md) exercises all six feature families together.
