# TODO

## Decide whether the target model needs PhysiMeSS

PhysiMeSS represents extracellular matrix fibers as agents. Once we choose the first tissue model, identify whether fiber orientation, forces between cells and fibers, or fiber remodeling affect the outcomes we need to measure.

If the model needs fibers, start with a small CPU fixture that demonstrates the required interactions. Use that fixture to decide how fibers should be stored, indexed for neighbor searches, and assigned to spatial partitions for the GPU port.

The original add-on and its examples are described in `3e222d2:addons/PhysiMeSS/README.md`. The standalone build currently has no PhysiMeSS dependency.
