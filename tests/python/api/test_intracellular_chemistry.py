from dataclasses import replace
from pathlib import Path

import pytest
from physicell import (
    Caspase9Timer,
    DNADamage,
    DormantOrigins,
    ForkRecovery,
    IntracellularChemistry,
    IntracellularReaction,
    IntracellularSpecies,
    Model,
    MolecularCheckpoint,
    ReactionRegulator,
    Replication,
    ReplicationForks,
)
from physicell.study import WellStudy
from physicell.well_material import inventory_weights

ROOT = Path(__file__).resolve().parents[3]


def test_recovery_components_round_trip_and_enforce_binding_inventories(tmp_path):
    example = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(example / "study.yaml")
    for component in ("caspase-turnover", "dormant-origins"):
        study = study.with_profile(example / "profiles/components" / (component + ".yaml"))
    model = next(study.resolve()).model
    cell = model.get_cell_type("epithelial")
    network = cell.phenotype.intracellular_chemistry
    timer = network.intrinsic_apoptosis.caspase9_timer
    forks = network.replication.forks
    assert isinstance(timer, Caspase9Timer)
    assert isinstance(forks.dormant_origins, DormantOrigins)
    timer = replace(timer, release_per_min=0.2)
    dormant = replace(forks.dormant_origins, sites_per_stalled_fork=2)
    network = replace(network, intrinsic_apoptosis=replace(network.intrinsic_apoptosis, caspase9_timer=timer),
                      replication=replace(network.replication, forks=replace(forks, dormant_origins=dormant)))
    cell.configure(intracellular_chemistry=network)
    path = tmp_path / "mechanisms.yaml"
    path.write_text(model.to_yaml())
    result = Model.from_yaml(path).get_cell_type("epithelial").phenotype.intracellular_chemistry
    assert result.intrinsic_apoptosis.caspase9_timer == timer
    assert result.replication.forks.dormant_origins == dormant
    with pytest.raises(ValueError, match="positive release"):
        replace(timer, release_per_min=0)
    with pytest.raises(ValueError, match="positive sites"):
        replace(dormant, sites_per_stalled_fork=0)
    with pytest.raises(ValueError, match="inventory"):
        replace(network, intrinsic_apoptosis=replace(network.intrinsic_apoptosis, apaf_subunits=5))
    with pytest.raises(ValueError, match="internal kinase"):
        invalid = replace(forks, dormant_origins=replace(dormant, kinase="absent"))
        replace(network, replication=replace(network.replication, forks=invalid))


def test_fork_recovery_profile_round_trips_and_preserves_analog_material(tmp_path):
    example = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(example / "study.yaml").with_profile(
        example / "profiles/components/fork-recovery.yaml")
    case = next(study.resolve())
    path = tmp_path / "recovery.yaml"
    path.write_text(case.model.to_yaml())
    network = Model.from_yaml(path).get_cell_type("epithelial").phenotype.intracellular_chemistry
    recovery = network.replication.forks.recovery
    assert isinstance(recovery, ForkRecovery)
    assert recovery.excised_analog == "excised_gemcitabine"
    assert inventory_weights(case.model, study.inventories)["drug"][0]["chemical_pool_excised_gemcitabine"] == 1
    with pytest.raises(ValueError, match="product pool"):
        replace(recovery, excised_analog=None)
    with pytest.raises(ValueError, match="distinct internal pool"):
        forks = replace(network.replication.forks, recovery=replace(recovery, excised_analog="dFdCTP"))
        replace(network, replication=replace(network.replication, forks=forks))


def test_fork_composition_keeps_analog_sites_in_the_other_bases_inventory(tmp_path):
    model = Model.from_yaml(ROOT / "examples/flat_well/mechanistic.yaml", input_root=ROOT)
    cell = model.get_cell_type("cancer")
    network = cell.phenotype.intracellular_chemistry
    forks = ReplicationForks(
        entry_phase=0, licensed_origins=4, template_bp=602214076, nucleotides_per_bp=0.25,
        additional_nucleotides_per_bp={"A": 0.75, "T": 0.75, "G": 0.25},
        speed_bp_per_min=1, late_kinase="kinase", late_firing_per_mM_min=1, stall_per_min=0, restart_per_min=1,
        restart_regulators=(ReactionRegulator(
            source="species", name="A", half=0.1, units="mM", effect="activate", hill=1),),
    )
    replication = Replication(phase=1, exit_phase=2, nucleotide="natural", analog="active", analog_weight=1, forks=forks)
    network = replace(network, species=(*network.species, IntracellularSpecies(name="kinase"),
                      *(IntracellularSpecies(name=k, inventory={k: 1}) for k in ("A", "T", "G"))),
                      replication=replication)
    cell.configure(intracellular_chemistry=network)
    path = tmp_path / "composition.yaml"
    path.write_text(model.to_yaml())
    read = Model.from_yaml(path)
    assert read.get_cell_type("cancer").phenotype.intracellular_chemistry.replication.forks == forks
    with pytest.raises(ValueError, match="positive corresponding rate"):
        replace(forks, restart_per_min=0)
    columns, _ = inventory_weights(read, {"A_source": "A"})["A_source"]
    assert columns == {"chemical_pool_A": 1, "dna_nucleotide": 3, "dna_analog": 3}
    for bad in ({"A": 2}, {"A": -1}, {"A": 0}, {"T": True}, {"": 1}, {"G": float("nan")}, ["A"]):
        with pytest.raises(ValueError):
            replace(forks, additional_nucleotides_per_bp=bad)
    for pool in ("natural", "active", "parent", "missing"):
        with pytest.raises(ValueError, match="distinct internal pools"):
            replace(network, replication=replace(replication, forks=replace(forks, additional_nucleotides_per_bp={pool: 1})))


def test_typed_chemistry_round_trips_without_initializing_a_membrane_alias(tmp_path):
    model = Model.from_yaml(ROOT / "examples/flat_well/mechanistic.yaml", input_root=ROOT)
    cell = model.get_cell_type("cancer")
    initial = cell.phenotype.intracellular_chemistry
    assert initial.replication.phase == cell.phenotype.cycle.initial_phase
    assert initial.record_fluxes
    network = IntracellularChemistry(
        species=(
            IntracellularSpecies(name="parent", substrate="compound"),
            IntracellularSpecies(name="product", initial_fmol=1.25),
        ),
        reactions=(IntracellularReaction(
            name="conversion", law="first_order", driver="parent", rate=0.25,
            reactants={"parent": 1}, products={"product": 1},
        ),),
        replication=Replication(phase=1, exit_phase=2, nucleotide="product", target_fmol=2, rate_fmol_per_min=3),
        record_fluxes=True,
    )
    cell.configure(intracellular_chemistry=network)
    output = tmp_path / "model.yaml"
    output.write_text(model.to_yaml())
    restored = Model.from_yaml(output)
    phenotype = restored.get_cell_type("cancer").phenotype
    assert phenotype.intracellular_chemistry._settings() == network._settings()
    assert phenotype.cycle.initial_phase == 1
    alias = restored.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["species"][0]
    assert "initial_fmol" not in alias
    assert phenotype.metabolism.membrane[0].transport_only


def test_checkpoint_inputs_round_trip_with_typed_regulators_and_phase_zero(tmp_path):
    model = Model.from_yaml(ROOT / "examples/flat_well/checkpoint.yaml", input_root=ROOT)
    cell = model.get_cell_type("cancer")
    network = cell.phenotype.intracellular_chemistry
    assert network.molecular_checkpoint == MolecularCheckpoint(
        phase=0, next_phase=1, activity="active_CDK2", mode="molecular",
        pause_mM=2e-6, resume_mM=5e-6, commit_mM=12e-6,
    )
    assert network.dna_damage.induction_regulators[0].name == "damaging_agent"
    reactions = {r.name: r for r in network.reactions}
    assert reactions["cyclin_E_synthesis"].phase == 0
    assert reactions["bind_p21"].law == "mass_action"
    assert reactions["p53_turnover"].regulators == (
        ReactionRegulator(source="dna_damage", effect="inhibit", half=2, units="lesions", hill=2),
    )
    cell.configure(intracellular_chemistry=network)
    path = tmp_path / "checkpoint.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("cancer").phenotype.intracellular_chemistry
    assert restored == network
    settings = cell.phenotype.intracellular_chemistry._settings()
    turnover = next(row for row in settings["reactions"] if row["name"] == "p53_turnover")
    assert "name" not in turnover["regulators"][0]


def test_checkpoint_rejects_invalid_units_phases_binding_and_undeclared_species():
    with pytest.raises(ValueError, match="units"):
        ReactionRegulator(source="dna_damage", effect="activate", half=2, units="mM", hill=1)
    with pytest.raises(ValueError, match="daughter fraction"):
        DNADamage(daughter_fraction=1.1)
    with pytest.raises(ValueError, match="requires replication"):
        IntracellularChemistry(
            species=[IntracellularSpecies(name="n")], dna_damage=DNADamage(shortage_lesions_per_fmol=2)
        )
    dimer = IntracellularReaction(name="bind", law="mass_action", reactants={"A": 2}, products={"AA": 1}, rate=1)
    assert dimer.reactants == {"A": 2}
    with pytest.raises(ValueError, match="two unit"):
        IntracellularReaction(name="bind", law="mass_action", reactants={"A": 3}, products={"AAA": 1}, rate=1)
    with pytest.raises(ValueError, match="pause_mM"):
        MolecularCheckpoint(phase=0, next_phase=1, activity="active", mode="molecular",
                            pause_mM=1, resume_mM=1, commit_mM=2)
    with pytest.raises(ValueError, match="phase index"):
        IntracellularReaction(name="make", rate=1, phase=0.5, products={"A": 1}, external=True)
    with pytest.raises(ValueError, match="internal species"):
        IntracellularChemistry(
            species=[IntracellularSpecies(name="inactive")],
            molecular_checkpoint=MolecularCheckpoint(
                phase=0, next_phase=1, activity="active", mode="gated_clock", pause_mM=0, resume_mM=1, commit_mM=2
            ),
        )


def test_study_can_change_rates_without_mutating_the_reference_network():
    model = Model.from_yaml(ROOT / "examples/flat_well/checkpoint.yaml", input_root=ROOT)
    base = model.get_cell_type("cancer").phenotype.intracellular_chemistry
    altered = base.with_reaction_rates({"p21_synthesis": 0, "bind_p27": 100})
    rates = {r.name: r.rate for r in altered.reactions}
    assert rates["p21_synthesis"] == 0 and rates["bind_p27"] == 100
    assert next(r.rate for r in base.reactions if r.name == "p21_synthesis") > 0
    assert [r.name for r in base.reactions] == [r.name for r in altered.reactions]
    with pytest.raises(ValueError, match="Unknown reactions"):
        base.with_reaction_rates({"unrecognized": 1})
    with pytest.raises(ValueError, match="nonnegative"):
        base.with_reaction_rates({"bind_p27": -1})


def test_division_partition_and_generation_are_typed_and_round_trip():
    from physicell import (
        DivisionPartition,
        IntracellularChemistry,
        IntracellularReaction,
        IntracellularSpecies,
    )
    from physicell.protein import ProteinProduction

    rule = DivisionPartition(name="message", pools=["transcript"], fraction=0.6)
    reaction = IntracellularReaction(name="make", generation=0, rate=1, products={"transcript": 1})
    chemistry = IntracellularChemistry(species=[IntracellularSpecies(name="transcript")],
                                       reactions=[reaction], division_partition=(rule,))
    settings = chemistry._settings()
    assert "shares" not in settings["division_partition"][0]
    assert settings["division_partition"][0]["fraction"] == 0.6
    assert IntracellularChemistry._read(settings)._settings() == settings
    for value in (-1, True, 0.5):
        with pytest.raises(ValueError):
            IntracellularReaction(name="invalid", generation=value, rate=1)
        with pytest.raises(ValueError):
            ProteinProduction(name="invalid", generation=value, synthesis_fmol_per_min=1,
                              residues_per_protein=1, energy_per_protein=4)
    with pytest.raises(ValueError):
        IntracellularChemistry(species=chemistry.species, division_partition=(rule, rule))
    with pytest.raises(ValueError):
        DivisionPartition(name="invalid", pools=["x"], fraction=2)


def test_empirical_joint_and_binomial_division_partitions_are_typed_and_validated():
    from physicell import (
        DivisionPartition,
        IntracellularChemistry,
        IntracellularReaction,
        IntracellularSpecies,
    )

    empirical = DivisionPartition(
        name="measured_pair", pools=("a", "b"), mode="empirical",
        shares=({"a": 0.6, "b": 0.4}, {"a": 0.3, "b": 0.7}),
    )
    count = DivisionPartition(name="free_count", pools=("molecule",), mode="binomial")
    model = IntracellularChemistry(
        species=(IntracellularSpecies(name="a"), IntracellularSpecies(name="b"),
                 IntracellularSpecies(name="molecule", initial_fmol=120_000 / 602_214_076)),
        division_partition=(empirical, count),
    )
    settings = model._settings()
    assert settings["division_partition"][0]["shares"] == [
        {"a": 0.6, "b": 0.4}, {"a": 0.3, "b": 0.7}
    ]
    assert "fraction" not in settings["division_partition"][1]
    assert IntracellularChemistry._read(settings)._settings() == settings

    with pytest.raises(ValueError, match="every partition pool"):
        DivisionPartition(name="missing", pools=("a", "b"), mode="empirical", shares=({"a": 0.5},))
    with pytest.raises(ValueError, match="fractions"):
        DivisionPartition(name="negative", pools=("a",), mode="empirical", shares=({"a": -0.1},))
    with pytest.raises(ValueError, match="integral initial molecule count"):
        IntracellularChemistry(
            species=(IntracellularSpecies(name="molecule", initial_fmol=0.0002),),
            division_partition=(count,),
        )
    with pytest.raises(ValueError, match="integral molecular inventory"):
        IntracellularChemistry(
            species=(IntracellularSpecies(name="molecule", initial_fmol=1 / 602_214_076,
                                          inventory={"residue": 1.5}),),
            division_partition=(count,),
        )
    with pytest.raises(ValueError, match="continuous reactions"):
        IntracellularChemistry(
            species=(IntracellularSpecies(name="molecule", initial_fmol=1 / 602_214_076),
                     IntracellularSpecies(name="product")),
            reactions=(IntracellularReaction(name="consume", reactants={"molecule": 1},
                                             products={"product": 1}, rate=1),),
            division_partition=(count,),
        )


@pytest.mark.parametrize("steps", [True, 1.9, 0, -1, 1025, float("inf"), float("nan"), "1.9"])
def test_clock_rejects_invalid_substeps_before_conversion(steps):
    with pytest.raises(ValueError, match="substeps"):
        IntracellularChemistry(species=(), substeps=steps)
    model = Model.from_yaml(ROOT / "examples/flat_well/mechanistic.yaml", input_root=ROOT)
    model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["substeps"] = steps
    with pytest.raises(ValueError, match="substeps"):
        model.get_cell_type("cancer").phenotype
    with pytest.raises(ValueError, match="substeps"):
        model.to_yaml()


@pytest.mark.parametrize("steps", [1, 4, 1024])
def test_clock_keeps_integer_substeps(steps):
    model = Model.from_yaml(ROOT / "examples/flat_well/mechanistic.yaml", input_root=ROOT)
    model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["substeps"] = str(steps)
    assert model.get_cell_type("cancer").phenotype.intracellular_chemistry.substeps == steps


def test_configurable_fork_routes_and_chromatin_round_trip_and_reject_conflicts(tmp_path):
    from physicell import ChromatinLocus, ForkRemodeling, ForkRepriming, ForkTolerance

    example = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(example / "study.yaml")
    for component in ("four-base-supply", "fork-recovery", "drug-recovery-enzymes", "terminal-extension",
                      "repriming", "fork-protection", "expression-memory"):
        study = study.with_profile(example / "profiles/components" / (component + ".yaml"))
    model = next(study.resolve()).model
    cell = model.get_cell_type("epithelial")
    chemistry = cell.phenotype.intracellular_chemistry
    forks = chemistry.replication.forks
    assert isinstance(forks.tolerance, ForkTolerance)
    assert isinstance(forks.remodeling, ForkRemodeling)
    assert isinstance(forks.repriming, ForkRepriming)
    locus, = chemistry.chromatin
    assert isinstance(locus, ChromatinLocus)
    changed = replace(forks, tolerance=replace(forks.tolerance, tract_bp=30),
                      repriming=replace(forks.repriming, exit_policy="carry"),
                      remodeling=replace(forks.remodeling, obstruction="shortage"))
    edited = replace(chemistry, replication=replace(chemistry.replication, forks=changed),
                     chromatin=(replace(locus, maintenance=0.5),))
    cell.configure(intracellular_chemistry=edited)
    path = tmp_path / "test.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("epithelial").phenotype.intracellular_chemistry
    assert restored.replication.forks == changed
    assert restored.chromatin == edited.chromatin
    with pytest.raises(ValueError, match="occupancy"):
        replace(locus, initial_persistent=0.2)
    with pytest.raises(ValueError, match="target"):
        replace(chemistry, chromatin=(replace(locus, transcription=["unknown"]),))
    for invalid in (replace(forks, recovery=None),
                    replace(forks, tolerance=replace(forks.tolerance, polymerase="dCTP")),
                    replace(forks, remodeling=replace(forks.remodeling, products={})),
                    replace(forks, repriming=replace(forks.repriming, primase="missing"))):
        with pytest.raises(ValueError):
            replace(chemistry, replication=replace(chemistry.replication, forks=invalid))
    with pytest.raises(ValueError):
        replace(forks.tolerance, speed_bp_per_min=-1)


def test_damage_response_public_inputs_and_invalid_combinations(tmp_path):
    from physicell import ForkCleavage, ForkTermination, LesionClass, LesionRepair, ReversibleCarrier

    from examples.flat_well.variation import comparison

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    base = ROOT / "examples/flat_well"
    study = dict(comparison(tmp_path, base / "variation_plate.csv", tmp_path, "response",
                            config=base / "damage-response.yaml", seeds=(17,)))["lognormal-empirical"]
    model = next(study.resolve()).model
    cell = model.get_cell_type("epithelial")
    network = cell.phenotype.intracellular_chemistry
    forks = network.replication.forks
    carrier = next(item.carrier for item in cell.phenotype.metabolism.membrane if item.carrier)
    assert isinstance(carrier, ReversibleCarrier)
    assert isinstance(forks.cleavage, ForkCleavage)
    assert isinstance(forks.termination, ForkTermination)
    breaks, oxidative = network.lesion_classes
    assert isinstance(breaks, LesionClass)
    assert isinstance(breaks.repair_routes[0], LesionRepair)
    edited = replace(breaks, repair_routes=(replace(breaks.repair_routes[0], rate_per_min=0.05),))
    cell.configure(intracellular_chemistry=replace(network, lesion_classes=(edited, oxidative)))
    path = tmp_path / "response.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("epithelial").phenotype
    assert restored.intracellular_chemistry.lesion_classes == (edited, oxidative)
    assert restored.intracellular_chemistry.replication.forks == forks
    assert next(item.carrier for item in restored.metabolism.membrane if item.carrier) == carrier
    with pytest.raises(ValueError):
        replace(network, lesion_classes=(breaks, breaks))
    with pytest.raises(ValueError):
        replace(network, lesion_classes=(breaks, replace(oxidative, lesions_per_cleavage=0.1)))
    with pytest.raises(ValueError):
        replace(network, lesion_classes=(oxidative,))
    with pytest.raises(ValueError):
        replace(carrier, competitor="other")
    with pytest.raises(ValueError):
        replace(forks.termination, extension_nt=True)
    with pytest.raises(ValueError):
        replace(forks.cleavage, rate_per_mM_min=-1)


def test_polymerase_kinetics_are_explicit_and_distinct_from_the_bypass_pool(tmp_path):
    from physicell import ForkPolymerase

    base = ROOT / "examples/flat_well"
    study = WellStudy.from_yaml(base / "study.yaml")
    for component in ("fork-recovery", "drug-recovery-enzymes", "terminal-extension",
                      "replicase-competition", "polymerase-handoff"):
        study = study.with_profile(base / "profiles/components" / (component + ".yaml"))
    model = next(study.resolve()).model
    cell = model.get_cell_type("epithelial")
    network = cell.phenotype.intracellular_chemistry
    r = network.replication
    f = r.forks
    assert isinstance(f.polymerase, ForkPolymerase)
    changed = replace(f, polymerase=replace(f.polymerase, analog_kcat_per_min=0),
                      tolerance=replace(f.tolerance, handoff_per_mM_min=0))
    cell.configure(intracellular_chemistry=replace(network, replication=replace(r, forks=changed)))
    path = tmp_path / "competition.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("epithelial").phenotype.intracellular_chemistry
    assert restored.replication.forks == changed
    with pytest.raises(ValueError, match="Km"):
        replace(f.polymerase, nucleotide_km_mM=0)
    with pytest.raises(ValueError, match="Handoff"):
        replace(f, polymerase=None)
    with pytest.raises(ValueError, match="handoff"):
        replace(f.tolerance, handoff_per_mM_min=-1)
    with pytest.raises(ValueError, match="analog_weight"):
        replace(r, analog_weight=0.5)
    for enzyme in ("absent", f.tolerance.polymerase, f.tolerance.bound_polymerase, r.nucleotide):
        with pytest.raises(ValueError, match="distinct internal"):
            invalid = replace(f, polymerase=replace(f.polymerase, enzyme=enzyme))
            replace(network, replication=replace(r, forks=invalid))
