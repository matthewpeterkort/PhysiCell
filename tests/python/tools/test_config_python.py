"""Check Python example source without importing the model under test."""

from textwrap import dedent

from tools.architecture.check_config_python import violations


def check(source):
    return violations("examples/test/model.py", dedent(source).lstrip("\n"))


def test_python_aliases_and_literal_identifiers():
    errors = check("""
        from physicell_api import CellLattice as Grid, Model as Config
        cell = "CD8 T cell"
        Grid(cell_type=cell)
        Config(user_parameters={})
    """)
    assert len(errors) == 2
    assert ":2: PC709 Invalid model identifier" in errors[0]
    assert ":4: PC710 Unknown configuration keyword user_parameters" in errors[1]


def test_public_constructors_and_independent_builders():
    errors = check("""
        import physicell_api as api
        from physicell import Model
        from physicell_api.Model import ModelT
        from examples.other.model import build_model
        api.Cell(cellType=0)
        api.NumberEntry(key="tumor", value=1)
        Model.from_yaml("model.yaml")
        api.Cell(motility={"speed": 2})
    """)
    for line, message in (
        (3, "Low-level"), (4, "The model imports construction code"),
        (5, "Generated constructor keyword cellType"), (6, "Manual named entry record"),
        (7, "The model loads configuration"), (8, "Structured Motility"),
    ):
        assert any(f":{line}: PC711 {message}" in error for error in errors)
    assert check("""
        import physicell_api as api
        api.Model(cell_profiles={"immune": api.CellProfile(motility=api.Motility(speed=2))})
    """) == []


def test_scalar_and_coordinate_style_follows_schema_types():
    errors = check("""
        import physicell_api as api
        api.Options(seed=0, clock_seed="false")
        api.Domain(x=[
            "-100", 100
        ])
        api.Substrate(label="123")
    """)
    assert len(errors) == 4
    for line, message in (
        (2, "Options.seed repeats its declared default"), (2, "Options.clock_seed uses text"),
        (3, "Domain.x spans multiple lines"), (4, "Domain.x uses text"),
    ):
        assert any(f":{line}: PC713 {message}" in error for error in errors)


def test_duplicate_mapping_keys_are_linted_before_python_discards_them():
    errors = check("""
        import physicell_api as api
        api.Model(cells={"tumor": api.Cell(), "tumor": api.Cell()})
    """)
    assert len(errors) == 1
    assert ":2: PC709 Duplicate mapping key" in errors[0]
