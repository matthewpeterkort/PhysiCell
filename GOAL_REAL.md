# Cancer simulation goals

| Priority | Feature | What's missing | Effort |
| --- | --- | --- | --- |
| 1 | Drug pharmacokinetics and pharmacodynamics | Scheduled drug exposure, clearance, accumulation, washout and delayed cellular response | Medium |
| 2 | Cell lineage tracking | Ancestry, generation, inherited mutations and clonal expansion | Small–medium |
| 3 | Cell-cycle-dependent drug response | Rules that distinguish cells in G1, S, G2 and M phases | Small |
| 4 | Drug-tolerant persister states | Treatment-induced adaptation, reversible resistance and recovery | Medium |
| 5 | Tumor metabolism | Coupled oxygen, glucose, lactate, acidity and nutrient-dependent growth | Medium |
| 6 | Vascular supply | Internal nutrient and drug delivery from spatially distributed blood vessels | Medium–large |
| 7 | Extracellular matrix | Collagen orientation, stiffness, degradation and remodeling | Large |
| 8 | Intracellular signaling | Molecular pathways governing cellular decisions and treatment response | Large |

## Current focus

Build [configurable cell and tissue mechanisms](docs/plans/tumor-biology/README.md). The model author specifies the biology. Verify inputs, state transitions, coupling, budgets and restart behavior. The table above records longer-term application ideas.
