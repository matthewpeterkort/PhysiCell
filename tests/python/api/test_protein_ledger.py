from types import SimpleNamespace

import pytest
from physicell.well_material import BathLedger, inventory_weights


def _case(tmp_path, *, recycling=True, balanced=True):
    reactions = [
        {"name": "burn", "law": "first_order", "driver": "ATP", "reactants": {"ATP": 1},
         "products": {"ADP": 1}},
        {"name": "proteasome", "law": "first_order", "driver": "P", "reactants": {"P": 1},
         "products": {}},
    ]
    species = [
        {"name": "amino_acids", "substrate": "aa"},
        {"name": "P"},
        {"name": "ATP", "initial_fmol": 5, "inventory": {"adenosine": 1}},
        {"name": "ADP", "initial_fmol": 5, "inventory": {"adenosine": 1}},
    ]
    if not balanced:
        species.append({"name": "chaperone", "inventory": {"chaperone": 1}})
        reactions[1]["reactants"]["chaperone"] = 1
    protein = {"name": "P", "synthesis_fmol_per_min": 1, "residues_per_protein": 2,
               "energy_per_protein": 2, "half_life_min": 60, "degradation_reactions": ["proteasome"]}
    if recycling:
        protein["recycling_fraction"] = 0.5
    definition = {
        "name": "epithelial",
        "phenotype": {
            "intracellular_chemistry": {"record_fluxes": True, "species": species, "reactions": reactions},
            "metabolism": {"membrane": [{"substrate": "aa", "transport_only": True}],
                           "atp": {"coupling": {"energy_pool": "ATP", "spent_energy_pool": "ADP"}}},
            "protein_synthesis": {"size_basis": "total", "reference_volume_um3": 1000,
                                  "capacity_fmol_residues_per_min": 4, "amino_acid_pool": "amino_acids",
                                  "energy_pool": "ATP", "spent_energy_pool": "ADP", "proteins": [protein]},
        },
    }
    insertion_path = tmp_path / "inserted.csv"
    insertion_path.write_text(
        "x,y,z,type,pool_fmol.amino_acids,pool_fmol.P\n"
        "10,10,0,epithelial,2,0\n", encoding="utf-8")
    model = SimpleNamespace(settings={"cell_definitions": [definition],
                                     "cell_insertions": [{"time": 0.5, "positions": "inserted.csv"}]},
                            input_root=tmp_path)
    case = SimpleNamespace(volume_ml=0.001, model=model)
    study = SimpleNamespace(inventories={"aa": "residues"}, protocol=SimpleNamespace(exchanges=()))
    return study, case


class _Frame:
    metadata = {"medium_changes_applied": 0}
    mesh = SimpleNamespace(voxel_volume=1e9, coordinates=((0,), (0,), (0,)))

    def __init__(self, material):
        self._material = material

    def well_material_fmol(self):
        return self._material


def _material(*, amino, protein, atp, adp, proteasome=0, removed=None, field=0):
    extents = {"chemical_extent_epithelial.synthesize_P": 0, "chemical_extent_epithelial.degrade_P": 0,
               "chemical_extent_epithelial.proteasome": 0, "chemical_extent_epithelial.burn": 0,
               "chemical_extent_epithelial.atp_recharged": 0, "chemical_extent_epithelial.atp_unused": 0,
               "chemical_extent_epithelial.maintenance_paid": 0,
               "chemical_extent_epithelial.maintenance_unmet": 0,
               "chemical_extent_epithelial.translation_capacity": 0}
    extents.update({"chemical_extent_epithelial.proteasome": proteasome})
    return {"field": {"aa": field},
            "intracellular": {"membrane_aa": amino, "chemical_pool_P": protein,
                              "chemical_pool_ATP": atp, "chemical_pool_ADP": adp},
            "reaction_extent": extents, "removed": removed or {}}


def test_residue_ledger_closes_recycling_loss_insertions_and_atp(tmp_path):
    study, case = _case(tmp_path)
    ledger = BathLedger(study, case)
    initial = _material(amino=10, protein=0, atp=5, adp=5)
    ledger.sample(_Frame(initial), 0)

    current = _material(amino=10, protein=0.25, atp=4.5, adp=4.5, proteasome=0.25,
                        field=0, removed={
                            "chemical_pool_P": 0.25, "membrane_aa": 0.5, "chemical_pool_ATP": 0.5,
                            "chemical_pool_ADP": 0.5, "chemical_extent_epithelial.synthesize_P": 0,
                            "chemical_extent_epithelial.degrade_P": 0.1,
                            "chemical_extent_epithelial.proteasome": 0,
                            "chemical_extent_epithelial.burn": 0.1,
                        })
    current["intracellular"]["chemical_pool_P"] = 0.25
    current["intracellular"]["chemical_pool_ATP"] = 4.5
    current["intracellular"]["chemical_pool_ADP"] = 4.5
    current["intracellular"]["membrane_aa"] = 10.0
    current["reaction_extent"].update({
        "chemical_extent_epithelial.synthesize_P": 1,
        "chemical_extent_epithelial.degrade_P": 0.15,
        "chemical_extent_epithelial.proteasome": 0.25,
        "chemical_extent_epithelial.burn": 0.4,
        "chemical_extent_epithelial.atp_recharged": 3,
        "chemical_extent_epithelial.atp_unused": 1,
        "chemical_extent_epithelial.maintenance_paid": 0.5,
        "chemical_extent_epithelial.maintenance_unmet": 0.2,
        "chemical_extent_epithelial.translation_capacity": 2,
    })
    ledger.sample(_Frame(current), 1)

    residue = ledger.ledger[-1]
    assert residue["inserted_fmol"] == pytest.approx(2)
    assert residue["net_clearance_fmol"] == pytest.approx(0.5)
    assert residue["residual_fmol"] == pytest.approx(0)

    diagnostics = next(row for row in reversed(ledger.protein_ledger) if row["record_type"] == "well_diagnostics")
    assert diagnostics["residues_recovered_fmol"] == pytest.approx(0.5)
    assert diagnostics["residues_lost_fmol"] == pytest.approx(0.5)
    assert diagnostics["carrier_fmol"] == pytest.approx(10)
    assert diagnostics["atp_recharged_fmol"] == pytest.approx(3)
    assert diagnostics["atp_unused_fmol"] == pytest.approx(1)
    assert diagnostics["maintenance_paid_fmol"] == pytest.approx(0.5)
    assert diagnostics["maintenance_unmet_fmol"] == pytest.approx(0.2)
    assert diagnostics["translation_capacity_fmol_residues"] == pytest.approx(2)
    assert diagnostics["atp_spent_fmol"] == pytest.approx(3)
    explicit = next(row for row in reversed(ledger.protein_ledger) if row.get("flux_name") == "epithelial.proteasome")
    assert explicit["extent_fmol"] == pytest.approx(0.25)
    assert explicit["residues_recovered_fmol"] == pytest.approx(0.25)
    assert explicit["residues_lost_fmol"] == pytest.approx(0.25)


def test_residue_inventory_weights_count_free_protein_and_membrane_precursor(tmp_path):
    study, case = _case(tmp_path)
    weights, sinks = inventory_weights(case.model, study.inventories)["aa"]
    assert weights["membrane_aa"] == 1
    assert weights["chemical_pool_P"] == 2
    assert sinks["chemical_extent_epithelial.degrade_P"] == pytest.approx(1)
    assert sinks["chemical_extent_epithelial.proteasome"] == pytest.approx(1)


def test_residue_audit_rejects_implicit_recycling_and_unbalanced_partner_tags(tmp_path):
    study, case = _case(tmp_path, recycling=False)
    with pytest.raises(ValueError, match="requires recycling_fraction"):
        BathLedger(study, case)

    study, case = _case(tmp_path, balanced=False)
    with pytest.raises(ValueError, match="balance partner tag chaperone"):
        BathLedger(study, case)



def test_inserted_membrane_amount_uses_measured_volume_unless_amount_is_given(tmp_path):
    study, case = _case(tmp_path)
    phenotype = case.model.settings["cell_definitions"][0]["phenotype"]
    phenotype["volume"] = {"total": 1000}
    phenotype["metabolism"]["membrane"][0]["initial_concentration"] = 2
    (tmp_path / "inserted.csv").write_text(
        "x,y,z,type,volume,pool_fmol.amino_acids\n"
        "10,10,0,epithelial,1500,\n"
        "20,10,0,epithelial,1750,0\n"
        "30,10,0,epithelial,,\n")
    ledger = BathLedger(study, case)
    ledger.sample(_Frame(_material(amino=0, protein=0, atp=0, adp=0)), 0)
    ledger.sample(_Frame(_material(amino=5, protein=0, atp=0, adp=0)), 1)
    assert ledger.ledger[-1]["inserted_fmol"] == pytest.approx(5)
    assert ledger.ledger[-1]["residual_fmol"] == pytest.approx(0)
