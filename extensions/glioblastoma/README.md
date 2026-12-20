# Glioblastoma model extension

Use a compiled extension for model-specific behavior that needs GPU code. The glioblastoma module is a worked example. It adds an oxygen-dependent phenotype rule and antigen-specific CAR T-cell docking and killing. The engine supplies cell storage, chemical fields, mechanics, scheduled cell insertion, and snapshots.

## Add a one-off model

1. Start with the [model configuration](../../docs/user-guide.md) and its existing behavior rules, custom scalars, and scheduled insertions. Put any additional model behavior under `extensions/<name>/`. Keep parameters and input data with the example that uses them.
2. Define `BioFVM::extensions::<name>::Model` in `model.h`. Give it the YAML key as `Model::name` and provide `Model::configure(const Inputs&, Requirements&)`. Resolve names and validate ranges here. Declare any rate writes and storage needs before the engine allocates cell state. The [host contract](../../src/extensions/model.h) defines the available declarations.
3. Define `Model::Device` in `device.h` with a constructor that accepts the configured model. Provide a trivially copyable `phenotype` functor or a `NoPhenotype` member named `phenotype`. Mark the functor operator with `KOKKOS_FUNCTION` as in [OxygenResponse](oxygen.h). The engine launches the parallel loop. A functor receives a [PhenotypeCell view](../../src/simulation/extensions/phenotype.h) and returns a live-cycle multiplier. Return `1` for cells outside the rule's scope.
4. For ordered interactions, reserve spring capacity with `Requirements::own_contacts` and implement `Device::contacts(const ContactPhase&)`. Launch each pass with [ContactPhase::dispatch](../../src/simulation/extensions/contacts.h). The callback receives the execution space, first block and block count. Pass that space to the Kokkos execution policy. Scratch storage is borrowed for this phase and reused by movement. The registry allows one ordered-contact owner and one writer per secretion or death rate.
5. Set `EXTENSIONS` to the module directory when building, as in `make EXTENSIONS=extensions/glioblastoma`. Enable the module under `extensions.<name>` in the model YAML. The default build discovers directories containing `model.h`. The [registry](../../src/extensions/registry.cpp) and [device dispatch](../../src/simulation/extensions/dispatch.h) bind modules through the generated catalog.

Run `./project_gpu --validate path/to/model.yaml` to check host configuration. On the target backend, run a short case with an observable assertion for the new behavior. Use [the glioblastoma tests](../../tests/python/integration/test_glioblastoma.py) as examples for checking contact behavior and treatment scheduling.

## Glioblastoma implementation

The [example model](../../examples/glioblastoma/model.yaml) is shared by the synthetic and reconstructed tissue runs. The device binding uploads a per-cell-type table of CAR T parameters. The engine calls the oxygen rule during phenotype updates and dispatches the contact passes after pair forces and before movement.

| File | Responsibility |
| --- | --- |
| [model.h](model.h) | Defines the module and its resolved tumor and CAR T parameters. |
| [config.cpp](config.cpp) | Reads the YAML, resolves names, and declares rate writers, deferred CAR T motility, and ownership of ordered contacts. |
| [device.h](device.h) | Binds the phenotype rule and launches the three contact passes through the engine's dispatch interface. |
| [oxygen.h](oxygen.h) | Sets tumor immunostimulant secretion and the hypoxia-dependent necrosis rate. Returns the live-cycle multiplier from local oxygen and the cell's oncoprotein level. |
| [contacts.h](contacts.h) | Implements spring resolution, docking and motility, and the application of contact events. |

## What happens during a contact update

1. **Resolve existing springs.** The extension applies spring forces and records detachments and successful kill events.
2. **Find new contacts.** Free CAR T cells check the first eligible tumor in their mechanics voxel. The target's antigen level and distance affect the attachment probability. This pass also updates CAR T motility, including any configured occupancy limit.
3. **Apply the events.** Each tumor processes the proposals for its links in resident slot order. A successful kill starts apoptosis. The model's `exchange_after_kill` setting controls when secretion and uptake coefficients refresh.

Each CAR T cell can hold one tumor attachment. The engine owns the spring storage and the scratch arrays borrowed during the contact phase. It synchronizes participating GPUs between passes. The [engine architecture](../../docs/engine-architecture.md#compiled-model-extensions) describes the shared extension contract.

## Example configuration

The [configuration guide](../../docs/user-guide.md#enable-the-glioblastoma-model-extension) lists the YAML settings and constraints. The [example README](../../examples/glioblastoma/README.md) covers running the model and inspecting snapshots. The [validation notes](../../docs/glioblastoma-validation.md) document the reference behavior and reproduction results.
