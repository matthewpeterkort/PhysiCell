# Study composition and file ownership

[Architecture index](README.md) · [Native boundaries](native.md) · [Analyst experience](../biological-systems-brief.md#the-analysts-view)

**One entry point per study.** Open `study.yaml` to see what runs. Follow explicit references to inspect the biology. Preserve a single-file alternative. Keep the selected interventions, order and inputs available without reading the code that generated the study.

## A tested file layout

I split the 3,400-line inline study from the [reconstructed W12 pilot](../biological-systems-implementation-plan.md#7-reproduce-the-preparation-probe) using the current [WellStudy reader](../../python/physicell/study.py). It produced a 54-line manifest, five primary inputs, 36 ordered additional profiles and the same plate CSV. Both 2,137-line native models were byte-identical to the inline version when generated in the same study root. Running resolution from a different working directory gave identical output. This checks configuration equivalence. GPU performance and user preference for this layout remain unmeasured.

```text
study.yaml                             composition order, seeds, inventories and hashes
plate.csv                              frozen shared plate for this comparison
cells/epithelial/base.yaml             named cell, initial pools and common behavior
compounds/gemcitabine/base.yaml        compound and targets
conditions/medium.yaml                 effective condition and parameter evidence
protocols/treatment.yaml               intervention schedule, wells and replicate inputs
observations/imaging.yaml              fields, reporter interpretation and readouts
modules/
  expression/transcription/ccnd1-promoter.yaml
  expression/inheritance/expression-memory.yaml
  cycle/entry/                         licensing and cell-cycle inputs
  cycle/withdrawal/p16-inhibition.yaml
  cycle/mitosis/mitotic-licensing.yaml
  damage/repair/                       checkpoints and repair
  fate/apoptosis/                      execution components
  mechanics/plate/                     attachment, footprint and contact
  medium/exchange/                     carrier binding and shared ligand
  medium/supply/                       oxygen and glucose
  observation/fluorescence/            biological reporter reactions
  pharmacology/processing/             carrier, activation and turnover
  replication/forks/                   stalling, protection and recovery
  resource/nucleotides/                precursor supply and competition
  resource/translation/                production under finite energy
```

The prototype separates the biological reporter from its optical threshold. Turning off molecular export changes the simulation. Rescoring saved channels at another threshold should leave the native sample history intact. Keep these operations distinct even if the study calls both of them “the reporter.”

### Trace a value across files

In the pilot, where did the oxygen diffusion coefficient come from? Start at `study.yaml` and follow two entries in load order.

1. The `cell` entry points to `cells/epithelial/base.yaml`. This existing profile also declares medium settings, including an initial coefficient of 600 µm²/min for oxygen.
2. The selected `modules/medium/supply/oxygen-in-medium.yaml` explicitly replaces `/microenvironment_setup/substrates/oxygen/physical_parameter_set/diffusion_coefficient`. It supplies 161400 µm²/min, labels the estimate and records the conversion.
3. Both resolved wells contained 161400. Removing the replacement declaration while keeping both values failed with the exact path above. Removing only the manifest entry restored 600 in both wells, even with the file still on disk.

This also shows what the prototype leaves unresolved. The cell file still owns part of the environment. At B1, move shared medium settings to a single environmental input after comparing the resolved wells. Keep the original baseline explicit. Let the analyst inspect both the winning value and the reason it replaced an earlier one.

### Composition rules

| Decision | Contract | Current path or remaining change |
| --- | --- | --- |
| What gets loaded | Only files explicitly declared by the study, in declared order. Never infer activation from directory contents. | The [study reader](../../python/physicell/study.py) accepts inline records and file paths. Base profiles resolve as cell, compound, condition, then the ordered additions. |
| Where paths start | Keep referenced inputs relative to the study root. File location may change without changing biological identity. | Preserve existing `input_root` behavior. File discovery in a library belongs to authoring. Frozen runs should carry the exact inputs they need. |
| Who owns a quantity | One initialized pool per owner and compartment. Many reactions may consume it. Distinct compartments require explicit connections. | The [resolver](../../python/physicell/composition/profiles.py) checks explicit imports and exports and rejects a second initializer even at equal values. |
| What may change | A conflicting value must declare its replacement. A parameter override must preserve units. | [Profile merging](../../python/physicell/study_profiles.py) checks conflicts and unused replacements. File-backed settings and parameter conflicts include both sources and YAML line positions. |
| What may be shared | Reuse chemistry and geometry definitions. Keep study-specific estimates, fits and observation conventions scoped to their study. | No implicit activation of a retrospective fit. A plate, dose, parameter source and optical threshold must be independently auditable. |
| What a name means | A file path locates data. A local name identifies a quantity within its declared scope. A stable identity links it to consumers. | Do not derive RNG keys, output IDs or biological names from filenames or directory iteration order. Preserve the existing draw and output contracts. |
| What counts as a duplicate | Reject duplicate YAML keys, duplicate definitions in one scope, accidental repeated module activation and two owners of an initial pool. | The current reader checks duplicate keys and conflicting writes. Test equal-valued duplicates separately. An explicit reference to a shared resource is allowed. |
| What changes between runs | Distinguish changed inputs, observations, numerical settings and materialized state. | A moved file can change an absolute filename or hash. Preserve original inputs for restart. Compare canonical settings plus content hashes in relocation tests and exact native bytes under one root. |

**Conflict probe.** A late overlay that changed `/overall/dt_diffusion` without a declared replacement failed during resolution. The diagnostic included the path. Improve it by naming both sources and values. Reject the entire invalid experiment before launching any well.

**Repeated profile probe.** At `c4f8ce4`, appending the selected oxygen profile a second time in `additional_profiles` or via `with_profile()` succeeded. Both wells exported identical native YAML to the single-selection case. The [culture builder](../../examples/flat_well/culture_study.py) checks duplicate recipe labels, but the [shared resolver](../../python/physicell/study_profiles.py) accepts this repeated replacement. Record that behavior at A0. The new resolver rejects duplicate activation in a scope. The [composition checks](../../tests/python/api/test_composition.py) retain reuse across distinct scopes.

**Scale rule.** Keep the order visible in one manifest while it remains readable. If reuse across multiple studies justifies named groups, expand their ordered members during host preparation and save the expanded list. Test cycles, duplicates, conflicting writes, absent dependencies and hash changes. The current reader does not promise recursive includes.

## Source library versus frozen run

The example tree above is a resolved study package. In the repository, keep reusable files in one library and study-specific inputs beside their protocol. An authoring tool may export a self-contained run with copied dependencies. Keep generated YAML, CSVs, checkpoints and plots out of the published source library.

```text
examples/flat_well/
  profiles/                            reusable model fragments by domain
  recipes/biology/                     structured inputs to builders
  controls/{plate,medium,cell}/         matched intervention matrices
  studies/
    gross/
      recipes/  observations/  retrospective/
      adapters/                        tables, importers and study-specific scoring
      study.yaml                       reproducible study entry when authored directly
  diagnostics/                         launchers and analyses for synthetic controls
tests/
  fixtures/wells/                      tiny deterministic inputs and independent expectations
  python/api/                          authoring, units and explicit overrides
  python/tools/                        example assembly and provenance
  python/integration/                  native transitions and replay
```

### Where the existing 100 component files belong

Within [profiles/components](../../examples/flat_well/profiles/components), 76 files passed `Profile.read` and 24 require a different reader. The format check leaves compatibility between profiles untested. The table proposes a unique destination relative to `examples/flat_well/` for every current basename, omitting `.yaml`. “Recipe” includes typed observations and control data consumed by a builder. Keep semantically incompatible readers separate.

| Proposed directory | Format | Existing basenames |
| --- | --- | --- |
| `profiles/plate/adhesion/` | Profile | `attached`, `plate-attachment`, `spreading`, `well-contact`, `well-vertical` |
| `profiles/medium/transport/` | Profile | `well-binding`, `well-cue`, `oxygen-medium`, `glucose-medium`, `ninth-field` |
| `profiles/compound/processing/` | Profile | `carrier-transport`, `cytidine-hydrolysis`, `dck-turnover`, `dctp-feedback`, `drug-triphosphate-hydrolysis`, `drug-recovery-enzymes` |
| `profiles/energy/production/` | Profile | `energy-responsive-translation`, `partial-protein-supply`, `production-variation` |
| `profiles/replication/supply/` | Profile | `four-base-supply`, `shared-rnr-feedback` |
| `profiles/replication/licensing/` | Profile | `cdc6-licensing`, `g1-licensing`, `licensing-cdk2`, `licensing-expression`, `physical-licensing` |
| `profiles/replication/firing/` | Profile | `continuous-firing`, `dormant-origins` |
| `profiles/replication/recovery/` | Profile | `fork-breaks`, `fork-protection`, `fork-recovery`, `fork-renewal`, `fork-restart-sensitivity`, `masked-termination`, `polymerase-handoff`, `repair-production`, `replicase-competition`, `replicase-renewal`, `repriming`, `terminal-extension` |
| `profiles/expression/inheritance/` | Profile | `ccnd1-promoter`, `daughter-e2f`, `expression-memory`, `finite-e2f`, `founder-e2f`, `maternal-message`, `no-e2f-renewal`, `rb-renewal`, `rb-s-phase-feedback` |
| `profiles/cycle/progression/` | Profile | `cycle-diagnostic`, `cyclin-a-supply`, `g1-cyclin-a-turnover`, `g2-e2f-clearance`, `p27-cyclin-a`, `s-e2f`, `s-kinase-release` |
| `profiles/fate/checkpoints/` | Profile | `checkpoint-sensors`, `g2-recovery`, `p21-source-off`, `p53-activity`, `p53-transactivation-off`, `pcna-p21` |
| `profiles/fate/withdrawal/` | Profile | `oxidative-withdrawal`, `p16-inhibition`, `withdrawal-bh3-block`, `withdrawal-feedback`, `withdrawal-memory` |
| `profiles/fate/apoptosis/` | Profile | `bax-capture`, `bax-insertion`, `caspase-turnover`, `procaspase-renewal`, `procaspase3-renewal`, `stochastic-pores` |
| `profiles/reporter/hdhb/` | Profile | `hdhb-reporter`, `hdhb-selectivity` |
| `studies/gross/retrospective/` | Profile | `gross-cleavage-fit` |
| `studies/gross/recipes/` | Recipe | `culture`, `gross` |
| `studies/gross/observations/` | Recipe | `hdhb-observation` |
| `recipes/biology/` | Recipe | `bax-traffic`, `dck`, `density`, `fork-pulse`, `mitotic-licensing`, `renewal`, `replication-control` |
| `controls/plate/` | Recipe | `plate-controls`, `spreading-controls` |
| `controls/medium/` | Recipe | `column-controls`, `disk-controls`, `geometry-controls`, `liquid-controls`, `oxygen-controls`, `reservoir-controls` |
| `controls/cell/` | Recipe | `communication-controls`, `controls`, `inheritance-controls`, `reentry-controls`, `resource-controls`, `spindle-controls` |

Move a family with its fixture, documentation, scripts and consumers. The [culture builder](../../examples/flat_well/culture_study.py) currently constructs paths from a component directory and a label. Replace those lookups with explicit references or a checked old-label-to-path table before moving any files. Audit relative paths embedded in YAML and remote job bundles. Reject ambiguous fallback. Keep previous runs frozen so a manifest update cannot silently reinterpret a checkpoint.

## Python package layout

Use subpackages internally. Keep `from physicell import Model`, existing module imports and `python -m physicell.study` working. Use thin existing entry modules while implementations move. Do not put both a package and a same-named module on the import path. Keep the dependency direction from authoring to model records and from analysis to captured data. Model records never import examples or measured outcomes.

| Proposed package | Current sources to separate | Boundary |
| --- | --- | --- |
| `physicell/definitions/{cell,chemistry,expression,replication,fate}/` | `config.py`, `biology.py`, `chemistry.py`, `fork_response.py`, `protein.py` | Definitions and local validation. Preserve public dataclasses and serialized keys. |
| `physicell/definitions/{field,medium,mechanics}/` | `fluid.py`, `extracellular.py`, `well_geometry.py`, `plate.py` | Physical inputs and local checks. Move result readers out of definition modules. |
| `physicell/composition/{profiles,resolution,diagnostics}/` | `study_profiles.py`, model resolution portions of `study.py` and `model.py` | Resolve names, evidence, units, conflicts and immutable variants once. No run or scoring imports. |
| `physicell/experiments/{protocols,founders,execution}/` | `study.py`, `founders.py`, `assay.py`, `conditioned_medium.py` and launch functions in `runner.py` | Produce a run from resolved inputs. Keep study-specific adapters in examples. |
| `physicell/analysis/{frames,lineage,microscopy,balances,scoring}/` | `snapshot.py`, `lineage.py`, `microscopy.py`, `well_*.py` readers, `withdrawal.py`, `study_scoring.py` and `visualization.py` | Read captured data. Keep optional rendering imports out of basic model loading. |

Move packages incrementally. Start with the resolver because it has an independent contract. Check the installed package from outside the checkout, both CLI routes, top-level exports, module-qualified imports and study-to-native YAML equivalence. Test clean installs as well as editable installs.
