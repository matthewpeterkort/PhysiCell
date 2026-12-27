"""V1 migration witnesses. Never refresh the references during a test run."""

import hashlib
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from runpy import run_path

import numpy as np
from integration.test_intracellular_chemistry_run import branching_model
from integration.test_protein_synthesis_run import protein_model
from mechanism_cases import composed_model, lifecycle_model, one_voxel
from physicell import Model, Snapshot
from resident_cases import ROOT, configure

from tools.models.convert_tumor_immune_extended import prepare

FIXTURES = ROOT / "tests/fixtures/schema_migration"
EXAMPLES = ("cell_collision", "glioblastoma", "immune_heterogeneity", "metabolism",
            "tumor_biology", "tumor_immune", "tumor_immune_extended")
RESIDENT = ("division", "asymmetric", "fusion", "ingest", "springs", "attack", "transformation",
            "necrosis", "removal", "seed-v2", "generated", "field-csv")
SHORT = tuple(f"short_{name}" for name in EXAMPLES) + ("limited", "disabled", "lifecycle", "translation", "no_transport", "full", "selected", "totals",
         "parent", "implicit", "copy", "clear", "cycle", "scheduled", "advanced", "simple", "gene",
         "forks", "replication", "apoptosis", "plate", "sheet", "well", "energy", "carbon", "oxidation", "biosynthesis", "carrier", "radial", "extrusion", "partition", "coupling", "regulated", "mitosis",
         "buffer", "circulation", "counted", "maturation", "responses", "timer", "damage", "empirical",
         "kinetics", "measured", "support", "disk", "csv", "named_carrier", "normal", "memory", "turnover", "licensing")


def dna(phenotype, forks):
    phenotype["cycle"] = dict(code=6, initial_phase=1, phase_transition_rates=[
        dict(start_index=i, end_index=(i + 1) % 4, value=0 if i < 2 else 1, fixed_duration=False)
        for i in range(4)])
    replication = dict(phase=1, exit_phase=2, nucleotide="nt", stress_per_fmol=0.1,
                       shortage_stress_per_fmol=0.1, repair_per_min=0.1, arrest_threshold=1,
                       recovery_threshold=0.5, initial_progress=0.01, initial_stress=0.1)
    if forks:
        replication["forks"] = dict(
            entry_phase=0, licensed_origins=2, initial_fired_origins=1, template_bp=1000,
            nucleotides_per_bp=2, speed_bp_per_min=20, stall_per_min=0.1, restart_per_min=0.1,
            late_kinase="kinase", late_firing_per_mM_min=1,
            origin_licensing=dict(free_helicase="free", loaded_helicase="loaded", helicases_per_origin=1,
                                  minimum_loaded_origins=1))
    else:
        replication.update(target_fmol=1, rate_fmol_per_min=0.2)
    phenotype["intracellular_chemistry"] = dict(
        species=[dict(name="nt", initial_fmol=2), dict(name="kinase", initial_fmol=1),
                 dict(name="free", initial_fmol=1, inventory={"h": 1}),
                 dict(name="loaded", initial_fmol=1, inventory={"h": 1})],
        replication=replication,
        lesion_classes=[dict(lesion_class="lesion", initial_lesions=2, lesions_per_min=1,
                             repair_per_min=0.1, daughter_fraction=0.5,
                             repair_routes=[dict(name="fix", enzyme="kinase", rate_per_min=0.1, turnover_per_min=1)])],
        molecular_checkpoint=dict(phase=2, next_phase=3, activity="kinase", pause_mM=0.1,
                                  resume_mM=0.2, commit_mM=0.5, mode="gated_clock"),
        mitosis=dict(phase=3, reference_units=2, attachment_per_min=1, detachment_per_min=0.1,
                     merotelic_probability=0.1, correction_per_min=1, nondisjunction_probability=0.1,
                     daughter_gain_probability=0.5, cytokinesis_failure_probability=0.1))


def apoptosis():
    pools = dict(pore="p", mitochondrial_c="c", cytosolic_c="c", apaf="a", loaded_apaf="ac",
                 pro9="x", active9="x", pro3="y", active3="y", cleavage_target="t")
    return dict(species=[dict(name=k, initial_fmol=1, inventory=dict.fromkeys(v, 1)) for k, v in pools.items()],
                intrinsic_apoptosis=dict(**{k: k for k in pools}, mitochondrial_fraction=0.2, cytosolic_fraction=0.6,
                                         conductance_um3_per_pore_min=1, assembly_per_mM_min=1,
                                         activation9_per_mM_min=1, activation3_per_mM_min=1, apaf_subunits=2,
                                         cleavage_per_mM_min=1, mode="observe"))


def regulation(name):
    return [dict(source="species", name=name, effect="activate", half=0.1, units="mM", hill=1)]


def kinetics(cell):
    cell["volume"] = dict(total=1000, nuclear=100)
    cell["intracellular_chemistry"] = dict(
        substeps=2, record_fluxes=True,
        species=[dict(name="A", initial_fmol=1, compartment="nucleus", inventory={"cargo": 1}),
                 dict(name="B", initial_fmol=0.1, compartment="cytoplasm", inventory={"cargo": 1}),
                 dict(name="E", initial_fmol=0.1), dict(name="I", initial_fmol=0.1)],
        reactions=[dict(name="convert", law="enzyme", driver="A", reactants={"A": 1}, products={"B": 1},
                        catalyst="E", inhibitor="I", rate=0.1, half_mM=1, inhibition_half_mM=0.2,
                        phase=0, generation=0),
                   dict(name="cross", driver="B", law="permeation", reactants={"B": 1}, products={"A": 1},
                        rate=1, area_um2=1)])


def fork_responses(cell):
    dna(cell, True)
    chemistry = cell["intracellular_chemistry"]
    chemistry["species"][0]["inventory"] = {"n": 1}
    for name, tag in dict(analog="a", excised="a", product="n", loss="a", tls="t", bound_tls="t", primase="p",
                          fill="f", remodel="r", restore="s", protect="q", bound_protect="q",
                          nuclease="nuc", atp="e", adp="e", cleave="c", polymerase="pol").items():
        chemistry["species"].append(dict(name=name, inventory={tag: 1},
                                         initial_fmol=0 if name.startswith("bound") else 0.1))
    replication = chemistry["replication"]
    replication["analog"] = "analog"
    replication["forks"].update(
        stall_per_analog=0.1, bp_per_collapse=2, gap_fill_bp_per_min=1, daughter_fraction=0.5,
        collapse_per_min=0.1, max_concurrent_forks=4, label_at_min=0.25,
        dormant_origins=dict(kinase="kinase", sites_per_stalled_fork=1, firing_per_mM_min=1),
        recovery=dict(shortage_restart_per_min=1, shortage_collapse_per_min=0.1),
        polymerase=dict(enzyme="polymerase", nucleotide_km_mM=1, analog_km_mM=1,
                        nucleotide_kcat_per_min=1, analog_kcat_per_min=1),
        tolerance=dict(polymerase="tls", bound_polymerase="bound_tls", recruitment_per_mM_min=1,
                       release_per_min=1, tract_bp=3, speed_bp_per_min=1, handoff_per_mM_min=1),
        repriming=dict(primase="primase", fill_enzyme="fill", recruitment_per_mM_min=1, gap_bp=1,
                       fill_bp_per_min=1, exit_policy="block"),
        termination=dict(extension_nt=1, extension_per_min=1),
        cleavage=dict(nuclease="cleave", rate_per_mM_min=1, turnover_per_min=1),
        remodeling=dict(remodeler="remodel", restorer="restore", protector="protect",
                        bound_protector="bound_protect", nuclease="nuclease", energy_pool="atp",
                        spent_energy_pool="adp", reversal_per_mM_min=1, restore_per_mM_min=1,
                        binding_per_mM_min=1, release_per_min=1, collapse_per_min=0.1,
                        degradation_bp_per_min=1, accessible_bp=1, atp_per_reversal=1,
                        atp_per_restoration=1, nuclease_turnover_per_min=1, obstruction="basal",
                        products=dict(nt="product", analog="loss")))
    controls = regulation("kinase")
    forks = replication["forks"]
    forks.update(licensing_kinase="kinase", early_kinase="kinase", early_firing_per_mM_min=1,
                 phosphorylation_per_mM_min=1, dephosphorylation_per_min=0.1, initial_phosphorylated=0.3,
                 firing_regulators=controls, restart_regulators=controls, collapse_regulators=controls,
                 nucleotides_per_bp=1, additional_nucleotides_per_bp={"extra": 1})
    chemistry["species"].extend([dict(name=name, inventory={"extra": 1}, initial_fmol=1)
                                 for name in ("extra", "spent")])
    forks["remodeling"]["products"]["extra"] = "spent"
    for route in ("tolerance", "repriming", "dormant_origins", "remodeling", "cleavage"):
        forks[route]["regulators"] = controls
    forks["tolerance"]["extension_regulators"] = controls
    forks["recovery"].update(analog_repair_per_min=0.1, analog_collapse_per_min=0.1,
                              repair_regulators=controls, excised_analog="excised")
    replication.update(analog_weight=1, death_rate_per_stress=0.01)
    lesion = chemistry["lesion_classes"][0]
    lesion.update(lesions_per_cleavage=1, lesions_per_collapse=1, synthesis_lesions_per_fmol=1,
                  analog_lesions_per_fmol=1, shortage_lesions_per_fmol=1, induction_regulators=controls,
                  repair_regulators=controls)
    lesion["repair_routes"][0].update(phase=1, regulators=controls, energy_pool="atp", spent_energy_pool="adp",
                                      energy_per_lesion=1)


def expression(case):
    model = protein_model(20)
    model.settings["track_lineage"] = True
    phenotype = model.settings["cell_definitions"][0]["phenotype"]
    synthesis = phenotype["protein_synthesis"]
    protein = synthesis["proteins"][0]
    protein.update(half_life_min=2, recycling_fraction=0.5, translation_activity=dict(
        on_rate_per_min=1, off_rate_per_min=1, initial="on", daughter="inherit"))
    protein.update(priority=1, phase=0, generation=0, regulators=regulation("ATP"),
                   turnover_regulators=regulation("ATP"))
    synthesis["capacity_regulators"] = regulation("ATP")
    if case == "counted":
        protein.update(synthesis_fmol_per_min=1e-8, counting=dict(initial_molecules=2))
    else:
        phenotype["intracellular_chemistry"]["species"].append(dict(name="immature"))
        protein.update(immature_pool="immature", maturation_per_min=1)
        synthesis.update(size_basis="solid", solid_growth=dict(
            proteins=["P"], solid_um3_per_fmol_residue=2, nuclear_fraction=0.25),
            expression_capacities=[dict(name="group", targets=["P"], log_sigma=0.1, rho=0.5)])
    return model


def liquid(case, data):
    data["track_medium"] = True
    if case == "buffer":
        data["medium_schedule"] = [dict(action="replace", time=0.25, substrate="glucose", fraction=0.25, concentration=2)]
        data["buffer_model"] = dict(acid_field="glucose", initial_ph=7, water_p_kw=14,
                                    components=[dict(name="buffer", pka=7, kind="closed", total_mM=1),
                                    dict(name="gas", pka=6, kind="open_co2", co2_mM=1)], share_voxel_response=False)
        return
    plate(data, data["cell_definitions"][0]["phenotype"], False)
    data["domain"].update(x_min=-200, x_max=200)
    data["track_lineage"] = True
    data["plate_washes"] = [dict(time=0.25, remove_suspended=0.1, remove_unbound=0.1, remove_attached=0)]
    fields = data["microenvironment_setup"]["substrates"]
    product = deepcopy(fields[0])
    product.update(name="bound", initial_condition=0)
    fields.append(product)
    data["well_fluid"] = dict(initial_ml=4e-6, geometry=dict(shape="measured", depths_um=[50, 50]),
        circulation=[dict(from_voxel=i, to_voxel=1-i, flux_um3_per_min=1) for i in range(2)],
        surface_gases=[dict(substrate="oxygen", equilibrium_mM=0.3, velocity_um_per_min=1)],
        events=[dict(time=0.25, withdraw_ml=1e-7, evaporate_ml=0, add_ml=1e-7,
                     fresh_mM=dict(glucose=2, oxygen=0.2, bound=0))],
        chemistry=dict(substeps=2, inventories=dict(glucose={"g": 1}, oxygen={"o": 1}, bound={"g": 1, "o": 1}),
            binding=[dict(name="bind", solute="glucose", partner="oxygen", complex="bound",
                          association_per_mM_min=1, dissociation_per_min=0.1)],
            conversions=[dict(name="unbind", reactant="bound", products=dict(glucose=1, oxygen=1), rate_per_min=0.1)],
            adsorption=[dict(name="surface", solute="glucose", initial_occupancy=0, association_per_mM_min=1,
                             dissociation_per_min=0.1, loss_per_min=0, capacity_fmol_per_um2=0.001, site_weights=[1, 1])]))


def example_variant(name):
    """Limit the horizon and sample size without changing any biological clocks."""
    model = Model.from_yaml(ROOT / "examples" / name / "model.yaml", input_root=ROOT)
    if name not in ("tumor_biology", "tumor_immune"):
        model.duration = float(model.settings["overall"]["dt_diffusion"])
    if name == "glioblastoma":
        grid = model.settings["initial_conditions"]["cell_positions"]["lattice"]
        grid.update(counts=[3, 3, 2], origin_um=[-12, -12, -6])
        for group in model.settings["cell_insertions"][0]["lattice"]["groups"]:
            group["count"] = 2
    if name == "tumor_immune_extended":
        grid = model.settings["initial_conditions"]["cell_positions"]["lattice"]
        for group in grid["groups"]:
            group["count"] = 3
        # Both doses fall outside this variant's horizon.
        del model.settings["cell_insertions"]
    return model


def short_model(case):
    if case.startswith("short_"):
        return example_variant(case.removeprefix("short_"))
    if case == "turnover":
        model = protein_model(20)
        cell = model.settings["cell_definitions"][0]["phenotype"]
        chemistry = cell["intracellular_chemistry"]
        chemistry["species"].append(dict(name="bound", initial_fmol=0.1, inventory={"P": 1}))
        chemistry["reactions"] = [dict(name="degrade", law="first_order", driver="bound",
            reactants={"bound": 1}, rate=0.1, external=True)]
        cell["protein_synthesis"]["proteins"][0].update(degradation_reactions=["degrade"], recycling_fraction=0.5)
        return model
    if case == "memory":
        model = protein_model(0)
        phenotype = model.settings["cell_definitions"][0]["phenotype"]
        synthesis = phenotype["protein_synthesis"]
        synthesis["size_basis"] = "solid"
        substrates = model.settings["microenvironment_setup"]["substrates"]
        for name in ("oxygen", "glucose", "lactate"):
            substrates.append(dict(name=name, units="mM", initial_condition=0,
                                   physical_parameter_set=dict(diffusion_coefficient=0, decay_rate=0)))
        phenotype["metabolism"].update(
            uptake=[dict(substrate=name, max_rate=1, half_saturation=1) for name in ("oxygen", "glucose")],
            glycolysis=dict(glucose="glucose", lactate="lactate", lactate_per_glucose=2),
            atp=dict(oxygen="oxygen", lactate="lactate", p_to_o2=5, leak_weight=0,
                     atp_linked_fraction=1, leak_fraction=0, glycolytic_atp_per_lactate=1,
                     coupling=dict(energy_pool="ATP", spent_energy_pool="ADP", size_basis="solid",
                                   reference_volume_um3=1000, maintenance_fmol_per_min=1,
                                   maintenance_memory_min=2, max_recharges_per_carrier_per_min=1)),
        )
        synthesis["capacity_regulators"] = [
            dict(source="maintenance_shortfall", units="none", effect="inhibit", half=0.5, hill=1)
        ]
        return model
    if case in ("counted", "maturation"):
        return expression(case)
    if case == "lifecycle":
        model = lifecycle_model()
        model.settings["track_lineage"] = True
        model.settings["cell_definitions"][2]["phenotype"]["intracellular_chemistry"]["species"].append(dict(name="signal", initial_fmol=1))
        locus = model.settings["cell_definitions"][2]["phenotype"]["intracellular_chemistry"]["chromatin"][0]
        locus.update(writer=regulation("signal"), eraser=regulation("signal"), write_per_min=0.1, erase_per_min=0.1)
        return model
    if case in ("limited", "disabled"):
        model = composed_model()
        model.settings["cell_definitions"][0]["phenotype"]["metabolism"]["conversions"][0]["hypoxic_yield_per_uptake"] = 1.5
        if case == "disabled":
            model.settings["cell_definitions"][0]["phenotype"]["metabolism"] = {"uptake": []}
        return model
    if case in ("translation", "no_transport"):
        return protein_model(20 if case == "translation" else 0)
    if case in ("full", "selected", "totals"):
        model = branching_model()
        if case != "full":
            model.settings["save"]["full_data"]["flux_columns"] = (
                [] if case == "totals" else ["chemical_rate_spheroid.A_only"])
        return model
    model = one_voxel(steps=3)
    data = model.settings
    definitions = data["cell_definitions"]
    cell = definitions[0]["phenotype"]
    if case in ("parent", "implicit", "copy", "clear"):
        child = dict(name="child", ID=1, phenotype={})
        if case in ("parent", "clear"):
            child["parent_type"] = "HCT116"
        if case == "clear":
            child["phenotype"]["metabolism"] = {"uptake": []}
        if case == "copy":
            data["options"]["legacy_cell_defaults_copy"] = True
        definitions.append(child)
        data["initial_conditions"]["cell_positions"]["cells"][0]["cell_type"] = "child"
    elif case == "cycle":
        cell["cycle"] = dict(code=2, initial_phase=1, initial_elapsed=0.1, phase_durations=[
            dict(index=0, value=5, fixed_duration=True), dict(index=1, value=3, erlang_stages=2),
            dict(index=2, value=7, fixed_duration=False)])
        definitions[0]["custom_data"] = {"pair": dict(value="1,2", units="fmol", conserved=True)}
    elif case == "scheduled":
        data["save"].update(SVG={"enabled": "false"}, legacy_data={"enabled": "false"})
        data["save"]["full_data"]["lineage_columns"] = ["ID"]
        data["settings"] = {"label": "metadata"}
        data["options"].update(gpu_mechanics_bin_width=15, gpu_spring_degree=2, gpu_mechanics_work="spatial")
        data["initial_conditions"]["cell_positions"]["cells"][0]["behaviors"] = {"migration speed": 0.1}
        data["custom_metadata"] = {"label": "CD8 T cell", "notes": ["on", "off"]}
        data["cell_insertions"] = [dict(time=t, cells=[dict(cell_type="HCT116", position_um=[x, 0, 0],
                                                            volume_um3=1000 + x, phase_elapsed_min=0.1)])
                                   for t, x in [(0.25, 25), (0.2, -30)]]
        data["cell_insertions"][0]["defaults"] = dict(cell_type="HCT116")
    elif case in ("advanced", "simple"):
        data["initial_conditions"]["cell_positions"]["cells"][0]["motility_angle_rad"] = 0.1
        cell["motility"] = dict(speed=1, persistence_time=1, migration_bias=0.5, options=dict(
            enabled=True, use_2D=True, chemotaxis=dict(enabled=True, substrate="glucose", direction=-1),
            advanced_chemotaxis=dict(enabled=case == "advanced", normalize_each_gradient=True,
                                     chemotactic_sensitivities=[dict(substrate="oxygen", value=1)])))
    elif case == "kinetics":
        kinetics(cell)
        data["track_lineage"] = True
    elif case == "csv":
        data["initial_conditions"]["cell_positions"] = dict(enabled=True, type="csv", csv_data="x,y,z,type\n0,0,0,HCT116\n")
    elif case == "normal":
        definitions[0]["initial_parameter_distributions"] = dict(enabled=True, distributions=[
            dict(enabled=True, behavior="volume", type="Normal", check_base=False, mu=2000, sigma=20,
                 lower_bound=1800, upper_bound=2200)])
        cell["cell_interactions"] = dict(dead_phagocytosis_rate=0.1)
        cell["death"][0]["transition_rates"] = []
    elif case == "measured":
        dna(cell, False)
        cell["intracellular_chemistry"]["replication"]["analog"] = "free"
        data["initial_conditions"]["cell_positions"]["cells"][0].update(
            phase_index=1, replication_fraction=0.2, chromosome_units=2,
            dna_nucleotide_fmol=0.2, dna_analog_fmol=0, pools_fmol={"kinase": 2}, lesions_by_class={"lesion": 3})
    elif case == "support":
        cell["metabolism"]["support_footprint"] = True
    elif case == "disk":
        data["well_fluid"] = dict(initial_ml=1.5707963267948965e-6, layers=1, events=[],
                                 geometry=dict(shape="disk", center_um=[0, 0], radius_um=100))
    elif case == "licensing":
        dna(cell, True)
        chemistry = cell["intracellular_chemistry"]
        chemistry["species"][3]["initial_fmol"] = 0
        forks = chemistry["replication"]["forks"]
        forks["initial_fired_origins"] = 0
        forks["origin_licensing"]["limit_loading"] = True
        chemistry["replication"]["initial_progress"] = 0
        cell["cycle"]["initial_phase"] = 0
        chemistry["reactions"] = [dict(name="load", phase=0, cycle_state="cycling", law="first_order",
            driver="free", rate=1, reactants={"free": 1}, products={"loaded": 1})]
    elif case == "responses":
        fork_responses(cell)
    elif case in ("buffer", "circulation"):
        liquid(case, data)
    elif case == "damage":
        dna(cell, True)
        chemistry = cell["intracellular_chemistry"]
        del chemistry["lesion_classes"]
        chemistry["replication"]["analog"] = "free"
        chemistry["dna_damage"] = dict(lesion_class="damage", initial_lesions=1, lesions_per_min=1,
            repair_per_min=0.5, daughter_fraction=0.5, lesions_per_collapse=0, synthesis_lesions_per_fmol=1,
            analog_lesions_per_fmol=1, shortage_lesions_per_fmol=1, induction_regulators=regulation("kinase"),
            repair_regulators=regulation("kinase"))
        data["initial_conditions"]["cell_positions"]["cells"][0]["dna_lesions"] = 1
    elif case == "timer":
        network = apoptosis()
        network["intrinsic_apoptosis"]["caspase9_timer"] = dict(released9="released", release_per_min=1)
        network["species"].append(dict(name="released", inventory={"x": 1}))
        network["species"][6]["inventory"].update(a=2, c=2)
        cell["intracellular_chemistry"] = network
    elif case == "extrusion":
        plate(data, cell, False)
        cell["plate_attachment"].update(vertical_mobility=0.1, extrusion=dict(
            initiation_per_min=10, pressure_half=0.01, hill=1, stroke_um=2, speed_um_per_min=1))
    elif case in ("partition", "empirical"):
        cell["cycle"] = dict(code=5, phase_durations=[dict(index=0, fixed_duration=True, value=0.5)])
        cell["intracellular_chemistry"] = dict(species=[dict(name="A", initial_fmol=1)],
            division_partition=[dict(name="partition", pools=["A"], fraction=0.3, mode="fixed_fraction")])
        if case == "empirical":
            cell["intracellular_chemistry"]["division_partition"] = [
                dict(name="partition", pools=["A"], shares=[{"A": 0.4}], mode="empirical", orientation="random_sister")]
    elif case == "regulated":
        cell["volume"] = dict(total=1000, nuclear=100)
        cell["intracellular_chemistry"] = dict(
            species=[dict(name="N", compartment="nucleus", initial_fmol=0.001), dict(name="marker")],
            reactions=[dict(name="readout", rate=1, external=True, products={"marker": 1},
                            regulators=[dict(source="species", name="N", effect="activate",
                                             half=0.01, units="mM", hill=1)])])
    elif case == "mitosis":
        dna(cell, False)
        cell["intracellular_chemistry"]["mitosis"]["slippage"] = dict(cyclin="kinase", below_mM=0.1)
        for key in ("attachment", "merotely", "correction", "failure"):
            cell["intracellular_chemistry"]["mitosis"][key + "_regulators"] = regulation("kinase")
        cell["cycle"]["initial_phase"] = 3
        data["initial_conditions"]["cell_positions"]["cells"][0].update(chromosome_units=2, unattached_units=1, merotelic_units=0)
        cell["intracellular_chemistry"]["replication"]["initial_progress"] = 0
    elif case in ("plate", "sheet"):
        plate(data, cell, case == "sheet")
        if case == "plate":
            data["initial_conditions"]["cell_positions"]["cells"][0].update(
                plate_area_um2=200, plate_traction_pN=100, plate_gap_um=0, plate_attached=1)
    elif case == "gene":
        cell["intracellular_chemistry"] = dict(
            species=[dict(name="RNA")],
            reactions=[dict(name="make", rate=1e-8, products={"RNA": 1}, external=True),
                       dict(name="lose", law="first_order", driver="RNA", rate=1, reactants={"RNA": 1}, external=True)],
            gene_expression=[dict(transcript="RNA", synthesis="make", decay="lose", initial_molecules=1,
                                  on_rate_per_min=1, off_rate_per_min=1, initial="on", daughter="inherit",
                                  daughter_fraction=0.5)])
    elif case in ("replication", "forks"):
        dna(cell, case == "forks")
    elif case == "apoptosis":
        network = apoptosis()
        network["intrinsic_apoptosis"].update(mode="last_site_cleavage", target_sites=1, pore_counting="continuous")
        cell["intracellular_chemistry"] = network
    elif case == "well":
        data["track_medium"] = True
        data["well_fluid"] = dict(initial_ml=2e-6, geometry=dict(shape="measured", depths_um=[50]),
                                 events=[dict(time=0.25, withdraw_ml=1e-7, evaporate_ml=1e-8, add_ml=1e-7,
                                              return_sample=False, duration_min=0.25, withdrawal_mask=[1],
                                              evaporation_mask=[1], addition_mask=[1],
                                              fresh_mM=dict(glucose=2, oxygen=0.2))],
                                 chemistry=dict(substeps=2, inventories={"glucose": {"g": 1}}, adsorption=[dict(name="surface", solute="glucose",
                                     initial_occupancy=0, association_per_mM_min=1, dissociation_per_min=0.1,
                                     loss_per_min=0, capacity_fmol=1)]))
    else:
        metabolism(case, data, cell)
    return model


def metabolism(case, data, cell):
    fields = data["microenvironment_setup"]["substrates"]
    product = deepcopy(fields[0])
    product.update(name="lactate", initial_condition=0)
    fields.append(product)
    metabolic = cell["metabolism"]
    if case in ("carbon", "oxidation"):
        metabolic["membrane"] = [dict(substrate="glucose", kin=1, kout=1, initial_concentration=0.1, lysis_release_fraction=0.1, ingestion_transfer_fraction=0.1),
                                 dict(substrate="lactate", kin=1, kout=1, transport_only=True)]
    if case == "named_carrier":
        metabolic["membrane"] = [dict(substrate="lactate", kin=1, kout=1, transport_only=True,
            initial_concentration=0.1, carrier=dict(capacity_fmol_per_min=1, half_mM=0.2,
                                                    competitor="glucose", competitor_half_mM=0.1))]
    elif case == "carrier":
        metabolic["membrane"] = [dict(substrate="lactate", kin=1, kout=1, transport_only=True,
            initial_concentration=0.1, carriers=dict(first=dict(capacity_fmol_per_min=1, half_mM=0.2)))]
    elif case == "biosynthesis":
        metabolic["biosynthesis"] = dict(stoichiometry=[dict(substrate="glucose", coefficient=1)],
                maintenance=[dict(substrate="oxygen", rate=0.1)], requested_biomass_rate=0.2, volume_per_biomass_fmol=1)
        cell["growth"] = dict(biomass=dict(half_response=1, power=1))
    elif case in ("energy", "coupling"):
        metabolic["glycolysis"] = dict(glucose="glucose", lactate="lactate", lactate_per_glucose=1)
        metabolic["atp"] = dict(oxygen="oxygen", lactate="lactate", p_to_o2=2, leak_weight=1,
                                 atp_linked_fraction=0.8, leak_fraction=0.2, glycolytic_atp_per_lactate=1)
        cell["growth"] = dict(nutrient=dict(substrate="glucose", half_response=0.1, power=1))
        if case == "energy":
            acid = deepcopy(product)
            acid["name"] = "acid"
            fields.append(acid)
            metabolic["glycolysis"].update(hypoxic_lactate_per_glucose=1, acid="acid", acid_per_lactate=0.1)
            metabolic["share_voxel_response"] = True
        if case == "coupling":
            metabolic["atp"]["coupling"] = dict(energy_pool="ATP", spent_energy_pool="ADP",
                maintenance_fmol_per_min=0.1, reference_volume_um3=1000, max_recharges_per_carrier_per_min=1,
                size_basis="total")
            cell["intracellular_chemistry"] = dict(species=[
                dict(name=name, inventory={"adenosine": 1}, initial_fmol=1) for name in ("ATP", "ADP")])
    elif case == "oxidation":
        metabolic["oxidation"] = dict(substrate="glucose", oxygen="oxygen", product="lactate",
                                      oxygen_per_substrate=1, product_per_substrate=2)
    elif case == "carbon":
        metabolic["uptake"].append(dict(substrate="lactate", max_rate=1, half_saturation=0.1))
        metabolic["membrane"][1]["transport_only"] = False
        metabolic["carbon_entry"] = dict(species=[dict(substrate="glucose", carbon_atoms=6),
                                                  dict(substrate="lactate", carbon_atoms=3)],
            reactions=[dict(name="split", inputs=[dict(substrate="glucose", coefficient=1)],
                            outputs=[dict(substrate="lactate", coefficient=2)], requested_rate=0.1)])
    else:
        raise KeyError(case)


def plate(data, cell, sheet):
    data["plate_surface"] = dict(stiffness_kPa=6, ligand_sites_per_um2=100)
    data["initial_conditions"]["cell_positions"]["cells"] = [{"position_um": [x, 0, 0]} for x in (-6, 6)]
    cell["volume"] = dict(total=1000, nuclear=200, fluid_change_rate=0,
                          nuclear_biomass_change_rate=0, cytoplasmic_biomass_change_rate=0)
    cell["plate_attachment"] = dict(initial_gap_um=0, initially_attached=True, settling_um_per_min=0,
                                    attachment_per_min=0, detachment_per_min=0, division="inherit", death="release")
    cell["spreading"] = dict(initial_area_um2=200, target_area_um2=200, relaxation_min=1, minimum_height_um=5,
                             maximum_height_um=5, division="split", detachment="round",
                             traction=dict(initial_pN=1000, cell_modulus_kPa=5, contractile_strain=0.05,
                                           ligand_half_per_um2=100, relaxation_min=2))
    if sheet:
        data["plate_surface"]["coating_disk"] = dict(center_x_um=0, center_y_um=0, radius_um=8, exterior_fraction=0.5)
        data["finite_voronoi"] = dict(radius_um=10, preferred_height_um=5, area_modulus_pN_per_um3=1,
            perimeter_modulus_pN_per_um=0, preferred_shape_index=3.8, drag_pN_min_per_um=200,
            alignment_per_min=0, edge_propulsion_fraction=0, normal_drag_pN_min_per_um=1, area_tension_pN_per_um=0.1,
            basal_fibers=dict(half_area_um2=10, area_hill=1, basal_fraction=0.2, polar_fraction=0.2, aligned_fraction=0.2),
            anchorage=dict(half_area_um2=10, area_hill=1, crowded_drag_ratio=2, edge_drag_ratio=1))


def inputs(case, directory):
    if case in EXAMPLES:
        path = ROOT / "examples" / case / "model.yaml"
        model = (run_path(str(path.with_suffix(".py")))["build_model"]() if case == "tumor_immune_extended"
                 else Model.from_yaml(path, input_root=ROOT))
    elif case in RESIDENT:
        path, _ = configure(directory, case)
        model = Model.from_yaml(path, input_root=ROOT)
        if case == "field-csv":
            model.settings["microenvironment_setup"]["options"]["initial_condition"]["folder"] = ""
            path.write_text(model.to_yaml())
    else:
        if case == "radial":
            rules = directory / "rules.csv"
            rules.write_text("")
            prepare(FIXTURES / "radial.xml", rules, directory)
            model = one_voxel(steps=2)
            model.settings["initial_conditions"]["cell_positions"] = dict(
                enabled=True, type="csv", filename=str(directory / "cells.csv"))
        else:
            model = short_model(case)
            if case == "csv":
                csv = directory / "insert.csv"
                csv.write_text("x,y,z,type\n25,0,0,HCT116\n")
                model.settings["cell_insertions"] = [dict(time=0.25, positions=str(csv))]
        path = directory / "model.yaml"
        path.write_text(model.to_yaml())
    return model, path


def prepared(case, directory):
    model, path = inputs(case, directory)
    binary = directory / "model.bin"
    binary.write_bytes(model.to_bytes())
    result = {}
    output = directory / "records"
    for mode, source in [("yaml", path), ("binary", binary)]:
        subprocess.run([os.environ["PHYSICELL_CAPTURE"], mode, source, output], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        records = output.read_bytes().splitlines()
        current = {}
        for line in records:
            name, values = line.split(b"\t", 1)
            if name == b"counts":
                current["substrates"], current["behaviors"], current["signals"] = map(int, values.split())
                continue
            if name == b"population":
                current["locations"] = int(values.split(b" ", 2)[1])
            if name == b"insertion":
                step, size, _ = values.split(b" ", 2)
                current.setdefault("batches", []).append([int(float.fromhex(step.decode())), int(size)])
            current.setdefault(name.decode(), []).append(hashlib.sha256(values).hexdigest())
        result[mode] = current
    assert result["yaml"] == result["binary"], case
    return result["yaml"]


def snapshot(path):
    frame = Snapshot(path)
    ids = frame.cell_column("ID")
    order = np.argsort(ids)
    assert len(np.unique(ids)) == frame.cell_count
    metadata = frame.metadata
    columns = metadata["cells"]["columns"]
    schema = [columns, metadata["cells"]["types"], metadata["fields"]["substrates"],
              frame.space_units, frame.time_units, frame.simulation_time]
    discrete = {"cell_type", "cycle_model", "current_phase", "number_of_nuclei", "dead",
                "current_death_model", "is_motile", "chemotaxis_index", "chemotaxis_direction",
                "plate_attached", "sheet_neighbors", "generation"}
    indices = [c["index"] for c in columns if c["name"] in discrete]
    cells = frame.cells()[order]
    return {
        "schema": np.array(json.dumps(schema, separators=(",", ":"))),
        "ids": ids[order],
        "discrete": cells[:, indices],
        "cells": cells,
        "fields": frame.fields()[:, 4:].T,
        "totals": np.array(list(map(list, (pair.values() for pair in frame.flux_totals().values())))),
    }


def simulate(case, directory):
    _, path = inputs(case, directory)
    output = directory / "out"
    subprocess.run([os.environ["PHYSICELL_GOLDEN_CLI"], path, "--run-dir", output,
                    "--snapshots", "on", "--snapshot-format", "compact", "--capacity", "512"],
                   cwd=ROOT, stdout=subprocess.DEVNULL, check=True, timeout=60)
    arrays = {}
    for frame in ("initial", "final"):
        for name, values in snapshot(output / f"{frame}.json").items():
            arrays[f"{frame}_{name}"] = values
    for events in sorted(output.glob("*.csv")):
        arrays[events.stem] = np.array(events.read_text())
    return arrays


def record(directory, precision):
    """Explicit maintenance operation on a reviewed v1 reference checkout only."""
    from tempfile import TemporaryDirectory

    manifests = {}
    arrays = {}
    for case in (*EXAMPLES, *SHORT, *RESIDENT):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifests[case] = prepared(case, path)
            if case not in EXAMPLES:
                for key, value in simulate(case, path).items():
                    arrays[f"{case}/{key}"] = value
    (directory / f"prepared-{precision}.json").write_text(json.dumps(manifests, indent=2) + "\n")
    np.savez_compressed(directory / f"serial-{precision}.npz", **arrays)
