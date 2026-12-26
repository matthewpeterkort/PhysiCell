import pytest
from physicell import Model, Snapshot
from resident_cases import ROOT, launch


def protein_model(influx):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["overall"].update(dt_diffusion=1, dt_mechanics=1, dt_phenotype=1, max_time=0.5)
    model.settings["domain"].update(
        x_min=-20, x_max=20, y_min=-20, y_max=20, z_min=-20, z_max=20, dx=40, dy=40, dz=40
    )
    model.settings["initial_conditions"]["cell_positions"]["cells"] = [
        {"position_um": [x, 0, 0]} for x in (-8, 8)
    ]
    model.settings["microenvironment_setup"]["substrates"][0].update(units="mM", initial_condition=0.01)
    exchange = dict(substrate="nutrient", kin=influx, kout=0, transport_only=True)
    chemistry = dict(
        species=[
            dict(name="aa", substrate="nutrient"),
            dict(name="ATP", initial_fmol=6, inventory={"adenosine": 1}),
            dict(name="ADP", inventory={"adenosine": 1}),
            dict(name="P"),
        ]
    )
    synthesis = dict(
        reference_volume_um3=1000,
        size_basis="total",
        capacity_fmol_residues_per_min=4,
        amino_acid_pool="aa",
        energy_pool="ATP",
        spent_energy_pool="ADP",
        proteins=[dict(name="P", synthesis_fmol_per_min=2, residues_per_protein=2, energy_per_protein=4)],
    )
    model.settings["cell_definitions"][0]["phenotype"].update(
        volume=dict(total=1000, nuclear=200, fluid_fraction=0.5),
        secretion=[],
        metabolism=dict(uptake=[], membrane=[exchange]),
        intracellular_chemistry=chemistry,
        protein_synthesis=synthesis,
    )
    return model


@pytest.mark.parametrize("influx", [20, 0])
def test_protein_model_inputs(influx):
    model = protein_model(influx)
    metabolism = model.to_object().cellDefinitions[0].phenotype.metabolism
    assert metabolism.uptake == []
    assert metabolism.membrane[0].kin == influx


@pytest.mark.native
@pytest.mark.parametrize("influx", [20, 0])
def test_protein_native_inputs(influx, validate_input):
    validate_input(protein_model(influx))


@pytest.mark.gpu
@pytest.mark.parametrize("influx", [20, 0])
def test_two_cells_cannot_translate_more_than_the_field_supplies(tmp_path, influx):
    path = tmp_path / "protein.yaml"
    path.write_text(protein_model(influx).to_yaml())
    output = tmp_path / "output"
    result = launch(
        ROOT / "project_gpu",
        path,
        "--capacity",
        "8",
        "--run-dir",
        output,
        "--snapshots",
        "on",
        "--snapshot-format",
        "compact",
    )
    assert result.returncode == 0, result.stderr
    frame = Snapshot(output / "final.json")
    ledger = frame.well_material_fmol()
    free = ledger["intracellular"]["membrane_nutrient"]
    incorporated = 2 * frame.cell_column("chemical_pool_P").sum()
    # One 40 µm cube at 0.01 mM holds 0.64 fmol before uptake.
    assert ledger["field"]["nutrient"] + free + incorporated == pytest.approx(0.64, abs=2e-6)
    if influx:
        assert 0 < incorporated <= 0.64
    else:
        assert incorporated == 0


@pytest.mark.native
def test_generated_reaction_identity_without_flux_output(validate_input):
    model = protein_model(0)
    chemistry = model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    chemistry["record_fluxes"] = False
    chemistry["species"].append(dict(name="marker", initial_fmol=0))
    chemistry["reactions"] = [dict(
        name="synthesize_P", law="constant", products={"marker": 1}, rate=1, external=True
    )]
    validate_input(model, "Duplicate reaction readout synthesize_P")
    chemistry["reactions"][0]["name"] = "label"
    validate_input(model)


@pytest.mark.native
@pytest.mark.parametrize("growth,memory", [(False, False), (True, False), (False, True), (True, True)])
def test_protein_column_requirements(growth, memory, validate_input):
    model = protein_model(0)
    phenotype = model.settings["cell_definitions"][0]["phenotype"]
    synthesis = phenotype["protein_synthesis"]
    synthesis["size_basis"] = "solid"
    if growth:
        synthesis["solid_growth"] = dict(proteins=["P"], solid_um3_per_fmol_residue=2, nuclear_fraction=0.25)
    if memory:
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
    validate_input(model)
