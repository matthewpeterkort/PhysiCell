# GPU programming vocabulary for PhysiCell

When you read a PhysiCell kernel, start with one question. **What does one parallel iteration own?** A phenotype update can work on one cell. A secretion update needs to account for every cell that changes the same chemical concentration at the same location. That difference determines which work can run in parallel.

## Ten terms for discussing the architecture

The terms are in the order I'd use them in a design review. Each concept links to a project that illustrates it. The last column gives you a prompt to use when exploring PhysiCell.

| Concept | Meaning in PhysiCell | What to ask an agent |
| --- | --- | --- |
| [Target-independent and target-specific code](https://llvm.org/docs/CodeGenerator.html) | A shared algorithm works across GPU vendors. A target-specific operation uses a particular vendor's tools, such as NVIDIA's Thrust library. | Which parts of the voxel sort would need to change for AMD? |
| [Algorithm and schedule separation](https://halide-lang.org/) | The algorithm defines the calculation. The schedule determines when and how to divide the work among threads. | Show me where the oxygen rule ends and the scheduling of phenotype updates begins. |
| [Execution space](https://kokkos.org/kokkos-core-wiki/API/core/execution_spaces.html) | A Kokkos execution space specifies where code runs. An instance can identify a particular CUDA stream or SYCL queue. | Which queue runs this batch, and what makes it wait for its inputs? |
| [Execution policy](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/ProgrammingModel.html) | A policy describes how Kokkos assigns work. A range assigns indices to workers. A team lets workers cooperate. | Why does diffusion use a range for some lines and teams for others? |
| [Memory space](https://kokkos.org/kokkos-core-wiki/API/core/view/view.html) | A memory space describes where data lives and which workers can access it. PhysiCell stores some cell volumes in host memory and others on the GPU. | Trace a volume update and identify each copy between host and device. |
| [Unmanaged views](https://kokkos.org/kokkos-core-wiki/API/core/view/view.html) | An unmanaged Kokkos view describes an existing buffer without owning it. The owner must keep the buffer alive until the last operation finishes. | Who owns this buffer, and when can another batch safely reuse it? |
| [Hierarchical parallelism](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/HierarchicalParallelism.html) | Work splits across teams and then among threads within a team. The diffusion solver uses temporary memory shared by teammates. | Which values do the threads share, and why does each barrier occur there? |
| [Stable sorting](https://docs.nvidia.com/cuda/archive/12.0.0/thrust/index.html) | Items with equal keys keep their original relative order. Cells assigned to the same grid location therefore retain their update order. | Show me a test that fails if equal keys change order. |
| [Feature discovery](https://docs.vulkan.org/guide/latest/enabling_features.html) | The engine checks what the selected devices support. Two visible GPUs may lack the peer access or atomic operations a shared simulation needs. | Which checks must pass before two GPUs can update the same population? |
| [Opaque handles](https://www.sqlite.org/c3ref/sqlite3.html) | A caller can own and use a resource without seeing how it stores its data. PhysiCell exposes a field handle while keeping its GPU buffers private. | Can the host create and release a field without including vendor headers? |

## How three terms fit together

In [phenotype dispatch](../src/simulation/population/phenotype/phenotype_dispatch.h), a batch of cell volumes moves from the host to the GPU, gets updated, then moves back. You can read the same operation from three angles.

- **Execution space** answers where the work runs. The two copies and the update use the same `space` for that batch.
- **Memory space** answers where the values live. The source uses `Kokkos::SharedHostPinnedSpace`, host memory that stays in place during transfer. The staging buffer uses `DeviceSpace`.
- **Execution policy** answers how the GPU divides the work. [`resident_phenotype`](../src/simulation/population/phenotype/phenotype.h) uses `RowRange` to assign the rows in the batch.

The [oxygen response](../extensions/glioblastoma/oxygen.h) expresses what happens to one tumor cell. You can change how low oxygen affects that cell without changing any of those three decisions.

## Why stable sorting can change a scientific result

A voxel is one box in the simulation grid. In the [shared-voxel test case](../tests/resident_cases.py), a tumor cell and a T cell occupy the same voxel. The chemical concentration starts at zero. For these particular rates and time step, the [exchange equation](../src/simulation/field/exchange.h) reduces to two operations.

| Cell | Effect on concentration |
| --- | --- |
| Tumor cell | Add 2, then divide by 2. |
| T cell | Divide by 2. |

| Update order | Starting value | After first cell | After second cell |
| --- | ---: | ---: | ---: |
| Tumor cell, then T cell | 0 | 1 | **0.5** |
| T cell, then tumor cell | 0 | 0 | **1.0** |

Both orders can run without simultaneous writes. Only the first gives the result required by [`test_secretion_order`](../tests/test_resident_model.py).

PhysiCell's [stable sort](../src/gpu/algorithms.h) groups cells by voxel while preserving the input order within each group. The [secretion kernel](../src/simulation/population/field_exchange.h) assigns one worker to each voxel and chemical pair. That worker applies the cell updates in order. Other pairs can run in parallel.
