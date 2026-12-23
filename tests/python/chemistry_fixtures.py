"""Static synthetic chemistry inputs shared by API and native integration tests."""

from pathlib import Path

from physicell import InitialConditions, Model
from physicell.study import WellStudy

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def damage_response_model():
    """Load the exported synthetic damage-response model used by regression checks."""
    _, exposed = WellStudy.from_yaml(ROOT / "examples/flat_well/profiles/pilot/experiment.yaml#damage").resolve()
    return exposed.model


def dck_model(positions=None):
    """Load the synthetic purified-dCK model, optionally overriding its plating CSV."""
    model = Model.from_yaml(FIXTURES / "dck_assay.yaml", input_root=ROOT)
    if positions is not None:
        model.configure_initial_conditions(InitialConditions(positions=positions))
    return model
