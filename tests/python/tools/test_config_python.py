"""Check Python example source without importing the model under test."""

from textwrap import dedent

from tools.architecture.check_config_python import violations


def check(source):
    return violations("examples/test/model.py", dedent(source).lstrip("\n"))


def test_python_aliases_and_literal_identifiers():
    errors = check("""
        import physicell as pc
        cell = "CD8 T cell"
        pc.CellLattice(cell_type=cell)
        pc.Model(user_parameters={})
    """)
    assert len(errors) == 2
    assert ":2: PC709 Invalid model identifier" in errors[0]
    assert ":4: PC710 Unknown configuration keyword user_parameters" in errors[1]


def test_public_constructors_and_independent_builders():
    errors = check("""
        import physicell as pc
        from physicell._generated.Model import ModelT
        import physicell._generated as generated
        from examples.other.model import build_model
        pc.Cell(cellType=0)
        pc.NumberEntry(key="tumor", value=1)
        pc.Model.from_yaml("model.yaml")
        pc.Cell(motility={"speed": 2})
    """)
    for line, message in (
        (2, "Use the public"), (3, "Use the public"), (4, "The model imports construction code"),
        (5, "Generated constructor keyword cellType"), (6, "Manual named entry record"),
        (7, "The model loads configuration"), (8, "Structured Motility"),
    ):
        assert any(f":{line}: PC711 {message}" in error for error in errors)
    assert check("""
        import physicell as pc
        pc.Model(seed=0, cell_profiles={"immune": pc.CellProfile(motility=pc.Motility(speed=2))})
    """) == []


def test_example_cannot_access_the_private_package_through_pc():
    (error,) = check("""
        import physicell as pc
        pc._generated.Model()
    """)
    assert ":2: PC711 Low-level generated FlatBuffers access" in error


def test_scalar_and_coordinate_style_follows_schema_types():
    errors = check("""
        import physicell as pc
        pc.Options(seed=0, clock_seed="false")
        pc.Domain(x=[
            "-100", 100
        ])
        pc.Substrate(label="123")
    """)
    assert len(errors) == 4
    for line, message in (
        (2, "Options.seed repeats its declared default"), (2, "Options.clock_seed uses text"),
        (3, "Domain.x spans multiple lines"), (4, "Domain.x uses text"),
    ):
        assert any(f":{line}: PC713 {message}" in error for error in errors)


def test_duplicate_mapping_keys_are_linted_before_python_discards_them():
    errors = check("""
        import physicell as pc
        pc.Model(cells={"tumor": pc.Cell(), "tumor": pc.Cell()})
    """)
    assert len(errors) == 1
    assert ":2: PC709 Duplicate mapping key" in errors[0]
