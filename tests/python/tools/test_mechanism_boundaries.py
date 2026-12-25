"""Historical lowering regressions and mandatory native reader selection."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_mechanisms import violations

SETUP = "src/core/simulation/intracellular/setup/"
LOWER = SETUP + "expression/translation.cpp"
DEVICE = "src/core/simulation/intracellular/device/allocation.h"
COMMIT = "src/core/simulation/intracellular/population/commit.h"
METABOLISM = "src/core/simulation/cell/metabolism/setup/"


@pytest.mark.parametrize(
    ("rule", "path", "source"),
    [
        # PR #47 hand-packed terms, generated identities and chromatin lookup.
        ("PC101", LOWER, "reaction.first = program.terms.size();"),
        ("PC101", LOWER, "program.terms.push_back({column, amount});"),
        ("PC101", LOWER, "program.reactions.push_back(reaction);"),
        ("PC101", LOWER, "BioFVM::chemistry_program& p; p -> reactions /*gap*/ . emplace_back();"),
        ("PC101", LOWER, "program.terms = other;"),
        ("PC101", LOWER, "program.reactions[i].end = n;"),
        ("PC102", SETUP + "pack_network.cpp", 'add_flux_name(definition.name + "." + reaction.name);'),
        (
            "PC103",
            METABOLISM + "pack.cpp",
            "void pack_metabolism(){auto& product = program.yields.emplace_back(); product = {source, real(y), real(h)};}",
        ),
        ("PC201", LOWER, "auto policy() -> AllocationPolicy;"),
        ("PC202", LOWER, "auto grants = batch.requests(); grants.share(w);"),
        ("PC202", LOWER, "Requests<chemical_reaction>::legacy(w);"),
        ("PC101", SETUP + "replication/forks.cpp", "void pack_nucleotides(){program.reactions.clear();}"),
        ("PC101", SETUP + "reaction_builder.h", "void bypass(){program.reactions.clear();}"),
        (
            "PC102",
            SETUP + "expression/chromatin.cpp",
            "auto& reaction = program.reactions[profile.reaction_first + (it - reactions.begin())];",
        ),
        (
            "PC102",
            LOWER,
            "program.reactions[profile.reaction_first + (it - inputs.chemistry.reactions.begin())];",
        ),
        ("PC102", LOWER, "append_generated_reaction(program, reaction, inputs, products);"),
        ("PC102", LOWER, "if (record_fluxes) builder.names.push_back(name);"),
        ("PC102", LOWER, "Reaction_Builder& b; b->identities[key] = id;"),
        ("PC102", LOWER, "program.flux_names = names;"),
        ("PC103", LOWER, "Metabolic_Producer{kind, source, product, flux, phase, yield, hypoxic};"),
        ("PC103", LOWER, "Metabolic_Producers map; map.emplace(key, value);"),
        ("PC103", LOWER, "program.yields.emplace_back();"),
        ("PC103", LOWER, "BioFVM::product_release product{column, amount, hypoxic};"),
        (
            "PC103",
            "cell/input/rules/load.cpp",
            "void parse_csv_rule_v3(){ if (source->kind == Signal_Kind::metabolic_release && !metabolism.glycolysis) reject(); }",
        ),
        (
            "PC201",
            "cell/expression/parameters.h",
            "PC_HOST_DEVICE primitives::AllocationPolicy policy() const {}",
        ),
        ("PC201", LOWER, "profile->allocation = AllocationPolicy::redistribute;"),
        ("PC201", LOWER, "reaction.redistribute = true;"),
        ("PC202", COMMIT, "batch.requests().legacy<true>(w);"),
        ("PC202", LOWER, "batch.requests().share(w);"),
        ("PC202", LOWER, "Requests<chemical_reaction> r; r.legacy(w);"),
        ("PC202", LOWER, "reaction_batch batch{a, b, c, d, e, profile.allocation};"),
        ("PC202", COMMIT, "void react(){reaction_batch batch{a, b, c, d, e};}"),
        ("PC202", COMMIT, "void react(){step.products(batch,w,p); step.allocate(batch,w);}"),
    ],
)
def test_mechanism_regressions(rule, path, source):
    (issue,) = violations(path, "\n" + source)
    assert issue.startswith(f"{path}:2: {rule} ")
    assert "\nFix: " in issue
    assert not list(violations(path, f'// {source}\n/* {source} */ R"cpp({source})cpp"'))


@pytest.mark.parametrize(
    ("path", "source"),
    [
        (
            SETUP + "reaction_builder.h",
            "void emit(){auto f = [&](){program.terms.push_back(x);}; program.reactions.push_back(r);}",
        ),
        (SETUP + "replication/forks.cpp", "void pack_response(){Reaction_Builder::append_replication_term(program, col, amount);}"),
        ("intracellular/input/read_network.cpp", "chemistry.reactions.push_back(authored);"),
        (LOWER, "builder.emit(name,r,a,b); builder.pack_chromatin(profile);"),
        (
            SETUP + "pack_network.cpp",
            "void pack_intracellular_chemistry(){builder.finish(profile, cell, labels);}",
        ),
        (METABOLISM + "producers.h", "void exchange(){return product_release{column,y,h};}"),
        (
            METABOLISM + "pack.cpp",
            "void pack_metabolism(){auto& p = program.yields.emplace_back(); p = producer.exchange(a,b);}",
        ),
        (LOWER, "product_release slot{}; if (metabolism.oxidation) use(slot);"),
        (
            SETUP + "allocation.h",
            "void resolve_allocation(){profile.allocation = policy; reaction.redistribute = true;}",
        ),
        (
            DEVICE,
            "void allocate(){if (batch.allocation == mixed) batch.requests().legacy<true>(w); batch.requests().share(w);}",
        ),
        (
            COMMIT,
            "void react(){reaction_batch b{fn(a,b), profile.allocation}; step.allocate(b,w); step.products(b,w,p);}",
        ),
        (LOWER, "other.share(w); if (r.redistribute == true) read();"),
    ],
)
def test_neighboring_mechanisms(path, source):
    assert not list(violations(path, source))


def audit(tmp_path, body, *options):
    """Run real collection, selection and reports against an isolated test module."""
    root = Path(__file__).resolve().parents[3]
    shutil.copy(root / "tests/python/conftest.py", tmp_path)
    (tmp_path / "mechanism_cases.py").write_text("""
from pathlib import Path
CLI = Path(__file__)

def validate_flatbuffer(case, error):
    case.append("flatbuffer")

def validate_yaml(case, directory, error):
    case.append("yaml")
""")
    (tmp_path / "test_contract.py").write_text("import pytest\n" + body)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(root / d) for d in ("src/python", "tests/python")),
        PHYSICELL_TEST_EXTENSION=str(tmp_path / "missing.so"),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--require-native",
            "--native-contracts",
            "-m",
            "native and not gpu",
            *options,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
        stdout=subprocess.PIPE,
    )


PAIRED = """
@pytest.mark.native
@pytest.mark.parametrize("case", [[], {}])
def test_pair(case, validate_input):
    pass
"""


def test_both_readers_execute(tmp_path):
    result = audit(
        tmp_path,
        """
@pytest.fixture
def native_extension():
    return object()

@pytest.mark.native
def test_reader(validate_input, request):
    case = []
    validate_input(case)
    assert case == [request.node.callspec.params["validate_input"]]
""",
    )
    assert result.returncode == 0 and "2 passed" in result.stdout, result.stdout


def test_native_collection_with_specific_exceptions(tmp_path):
    result = audit(
        tmp_path,
        PAIRED
        + """
@pytest.mark.native_yaml
def test_yaml(): pass
@pytest.mark.native
@pytest.mark.native_binary
def test_binary(native_extension): pass
""",
        "--collect-only",
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("body", "options", "message"),
    [
        (PAIRED.replace("@pytest.mark.native", ""), ["--collect-only"], "missing native marker"),
        (PAIRED, ["--collect-only", "-k", "yaml"], "deselected"),
        (
            PAIRED.replace(
                "@pytest.mark.native",
                '@pytest.mark.native\n@pytest.mark.parametrize("validate_input", ["yaml"])',
            ),
            ["--collect-only"],
            "expected flatbuffer and yaml",
        ),
        (
            PAIRED + "\n@pytest.mark.native\ndef test_direct(): model.validate_native()",
            ["--collect-only"],
            "bypasses",
        ),
        (PAIRED + "\ndef test_direct(): launch(cli, '--validate', path)", ["--collect-only"], "bypasses"),
        (
            PAIRED.replace("@pytest.mark.native", "@pytest.mark.native\n@pytest.mark.skip"),
            [],
            "required validation skipped",
        ),
        (PAIRED, [], "missing PHYSICELL_TEST_EXTENSION"),
        (
            '@pytest.mark.native\n@pytest.mark.parametrize("validate_input", ["flatbuffer", "yaml"])\n'
            "def test_empty(validate_input): pass",
            [],
            "call validate_input(model)",
        ),
    ],
)
def test_native_contract_gate(tmp_path, body, options, message):
    result = audit(tmp_path, body, *options)
    assert result.returncode != 0
    assert ": PC001 " in result.stdout and "Fix: " in result.stdout and message in result.stdout, (
        result.stdout
    )
