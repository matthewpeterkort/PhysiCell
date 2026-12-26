import pytest
from physicell import Model, Snapshot
from resident_cases import ROOT, launch


def protein_model(influx):
    model = Model.from_yaml(ROOT / "tests/fixtures/growing/model.yaml")
    model.settings["overall"].update(dt_diffusion=1, dt_mechanics=1, dt_phenotype=1, max_time=0.5)
    model.settings["domain"].update(
        x=[-20, 20], y=[-20, 20], z=[-20, 20], spacing=40
    )
    model.settings["initial"]["cells"] = [
        {"position_um": [x, 0, 0]} for x in (-8, 8)
    ]
    model.settings["substrates"]["nutrient"].update(units="mM", initial_condition=0.01)
    exchange = dict(kin=influx, kout=0, transport_only=True)
    chemistry = dict(
        species={'aa': {'substrate': 'nutrient'}, 'atp': {'initial_fmol': 6, 'inventory': {'adenosine': 1}}, 'adp': {'inventory': {'adenosine': 1}}, 'p': {}}
    )
    synthesis = dict(
        reference_volume_um3=1000,
        size_basis="total",
        capacity_fmol_residues_per_min=4,
        amino_acid_pool="aa",
        energy_pool="atp",
        spent_energy_pool="adp",
        proteins={'p': {'synthesis_fmol_per_min': 2, 'residues_per_protein': 2, 'energy_per_protein': 4}},
    )
    next(iter(model.settings["cells"].values())).update(
        volume=dict(total=1000, nuclear=200, fluid_fraction=0.5),
        secretion={},
        metabolism=dict(uptake=[], membrane={"nutrient": exchange}),
        intracellular_chemistry=chemistry,
        protein_synthesis=synthesis,
    )
    model.settings["native_names"] = dict(
        species={"atp": "ATP", "adp": "ADP", "p": "P"}, proteins={"p": "P"},
        by_cell={"spheroid": {"proteins": {"p": "P"}}},
    )
    return model


@pytest.mark.parametrize("influx", [20, 0])
def test_protein_model_inputs(influx):
    model = protein_model(influx)
    metabolism = model.to_object().cells[0].traits.metabolism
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
    chemistry = next(iter(model.settings["cells"].values()))["intracellular_chemistry"]
    chemistry["record_fluxes"] = False
    chemistry["species"]["marker"] = dict(initial_fmol=0)
    chemistry["reactions"] = {'synthesize_p': {'law': 'constant', 'products': {'marker': 1}, 'rate': 1, 'external': True}}
    model.settings["native_names"]["reactions"] = {"synthesize_p": "synthesize_P"}
    validate_input(model, "Duplicate reaction readout synthesize_P")
    del model.settings["native_names"]["reactions"]
    chemistry["reactions"]["label"] = chemistry["reactions"].pop("synthesize_p")
    validate_input(model)


@pytest.mark.native
@pytest.mark.parametrize("growth,memory", [(False, False), (True, False), (False, True), (True, True)])
def test_protein_column_requirements(growth, memory, validate_input):
    model = protein_model(0)
    phenotype = next(iter(model.settings["cells"].values()))
    synthesis = phenotype["protein_synthesis"]
    synthesis["size_basis"] = "solid"
    if growth:
        synthesis["solid_growth"] = dict(proteins=["p"], solid_um3_per_fmol_residue=2, nuclear_fraction=0.25)
    if memory:
        substrates = model.settings["substrates"]
        for name in ("oxygen", "glucose", "lactate"):
            substrates[name] = dict(units="mM", initial_condition=0, diffusion_coefficient=0, decay_rate=0)
        phenotype["metabolism"].update(
            uptake={name: {'max_rate': 1, 'half_saturation': 1} for name in ('oxygen', 'glucose')},
            glycolysis=dict(glucose="glucose", lactate="lactate", lactate_per_glucose=2),
            atp=dict(oxygen="oxygen", lactate="lactate", p_to_o2=5, leak_weight=0,
                     atp_linked_fraction=1, leak_fraction=0, glycolytic_atp_per_lactate=1,
                     coupling=dict(energy_pool="atp", spent_energy_pool="adp", size_basis="solid",
                                   reference_volume_um3=1000, maintenance_fmol_per_min=1,
                                   maintenance_memory_min=2, max_recharges_per_carrier_per_min=1)),
        )
        synthesis["capacity_regulators"] = [
            dict(source="maintenance_shortfall", units="none", effect="inhibit", half=0.5, hill=1)
        ]
    validate_input(model)
