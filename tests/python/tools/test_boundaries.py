"""Check source registration and include boundaries."""

import pytest

from scripts import check_state
from scripts.check_boundaries import includes, schema_errors, source_errors, violations

PRIMITIVE = "simulation/primitives/regulation/response.h"
STORAGE = "simulation/intracellular/state/resident.h"


def test_include_direction(tmp_path):
    def graph(leaf):
        for name, text in {
            PRIMITIVE: leaf,
            "simulation/precision.h": "#include <limits>",
            "simulation/primitives/helper.h": f'#include "{STORAGE}"' if "helper.h" in leaf else "",
            STORAGE: "",
            "simulation/population/advance.cpp": f'#include "{PRIMITIVE}"',
        }.items():
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(text)
        return includes(tmp_path)

    valid = graph('#include "simulation/precision.h"')
    assert not list(violations(valid))
    for include in (f'"{STORAGE}"', '"../../intracellular/state/resident.h"', '<simulation/primitives/helper.h>'):
        issues = list(violations(graph(f"#include {include}")))
        assert any(f"{PRIMITIVE}:1" in issue and STORAGE in issue for issue in issues)
    assert any("cycle" in issue for issue in violations(graph(f'#include "{PRIMITIVE}"')))
    with pytest.raises(ValueError, match="Kokkos_Core"):
        graph("#include <Kokkos_Core.hpp>")


def test_field_api_cannot_depend_on_cell_biology():
    graph = {"simulation/field/device.h": {"simulation/field/records/mesh/fiber.h": 7},
             "simulation/field/records/mesh/fiber.h": {"simulation/cell/fate/cycle/growth.h": 3}, "simulation/cell/fate/cycle/growth.h": {}}
    assert any("simulation/field/device.h:7" in error and "field code" in error for error in violations(graph))


@pytest.mark.parametrize(("owner", "target", "message"), (
    ("simulation/immune/model/signals.h", "simulation/immune/device/run.h", "model declarations"),
    ("simulation/intracellular/model/network.h", "simulation/intracellular/input/read.h", "model declarations"),
    ("simulation/intracellular/records/reaction.h", STORAGE, "local mechanisms"),
    ("simulation/mechanics/contact/forces.h", "simulation/mechanics/population/contacts/pair_geometry.h", "local mechanisms"),
    ("simulation/cell/rules/evaluate.h", "simulation/cell/rules/setup/pack.h", "local mechanisms"),
    ("simulation/cell/metabolism/oxidation.h", "simulation/cell/metabolism/setup/pack.h", "local mechanisms"),
    (STORAGE, "simulation/intracellular/setup/layout.h", "resident storage"),
    ("simulation/field/device.h", "simulation/mechanics/motion/movement.h", "field code"),
))
def test_mechanism_boundaries_survive_colocation(owner, target, message):
    bridge = "simulation/precision.h"
    graph = {owner: {bridge: 1}, bridge: {target: 2}, target: {}}
    assert any(message in issue and f"{owner}:1" in issue and target in issue for issue in violations(graph))


@pytest.mark.parametrize("backend", ("cuda", "sycl"))
def test_make_must_register_nested_sources_once(backend):
    host = ["src/core/simulation/immune/setup/pack.cpp", "src/core/simulation/intracellular/input/read_network.cpp", "src/core/simulation/intracellular/setup/pack_network.cpp",
            "src/core/simulation/mechanics/input/read.cpp", "src/core/simulation/field/setup/pack.cpp",
            "src/core/simulation/field/host/mesh.cpp", "src/core/simulation/population/setup/population.cpp",
            "src/core/simulation/cell/metabolism/setup/pack.cpp", "src/core/simulation/cell/rules/setup/pack.cpp"]
    device = ["src/core/simulation/immune/device/step.cpp", "src/core/simulation/immune/population/run.cpp", "src/core/simulation/intracellular/population/advance.cpp", "src/core/simulation/mechanics/population/advance.cpp",
              "src/core/simulation/field/device/diffusion/advance.cpp", "src/core/simulation/population/timestep.cpp",
              f"src/core/gpu/{backend}/context.cpp"]
    other = f"src/core/gpu/{'sycl' if backend == 'cuda' else 'cuda'}/context.cpp"
    graph = {source.removeprefix("src/core/"): {} for source in (*host, *device, other)}
    assert not list(source_errors(graph, host, device, backend))
    for sources in ([], host * 2, host + [other]):
        assert list(source_errors(graph, sources, device, backend))
    assert list(source_errors(graph, device, host, backend))


@pytest.mark.parametrize(("owner", "limit"), [("simulation/new.h", 20), ("simulation/population/state.h", 25)])
def test_direct_header_dependencies(tmp_path, owner, limit):
    header = tmp_path / owner
    header.parent.mkdir(parents=True)
    dependencies = [tmp_path / f"dep{i}.h" for i in range(limit + 1)]
    for path in dependencies:
        path.touch()
    dependencies[0].write_text(f'#include "{dependencies[-1].name}"')
    direct = "".join(f'#include "{path.name}"\n' for path in dependencies[:-1])
    header.write_text(direct + '#include "dep0.h"\n#include <vector>\n')
    assert not list(violations(includes(tmp_path)))
    header.write_text(direct + f'#include "{dependencies[-1].name}"')
    issue, = violations(includes(tmp_path))
    assert f"{owner}:{limit + 1}: PC501 {limit + 1} direct project includes" in issue and "\nFix: " in issue
    header.rename(header.with_suffix(".cpp"))
    assert not list(violations(includes(tmp_path)))


@pytest.mark.parametrize("header", ["physicell_api/model_generated.h", "flatbuffers/flatbuffers.h"])
def test_flatbuffers_cannot_reach_device_sources(tmp_path, header):
    host = tmp_path / "io/input/adapter.h"
    host.parent.mkdir(parents=True)
    host.write_text(f'#include "{header}"')
    assert not list(violations(includes(tmp_path)))
    device = tmp_path / "simulation/population/advance.cpp"
    device.parent.mkdir(parents=True)
    device.write_text('#include "io/input/adapter.h"')
    assert any(header in error and "host-only" in error for error in violations(includes(tmp_path)))


def test_yaml_stays_in_loader(tmp_path):
    host = tmp_path / "io/input/loader.cpp"
    host.parent.mkdir(parents=True)
    host.write_text("#include <yaml.h>")
    assert not list(violations(includes(tmp_path)))
    reader = tmp_path / "simulation/run/input/settings.cpp"
    reader.parent.mkdir(parents=True)
    reader.write_text("#include <yaml.h>")
    assert any("libyaml" in error for error in violations(includes(tmp_path)))


@pytest.mark.parametrize("dependency", [
    '#include "../../generated/cpp/physicell_api/model_generated.h"',
    '#include <src/generated/cpp/physicell_api/model_generated.h>',
    '#include "../../../third_party/flatbuffers/include/flatbuffers/flatbuffers.h"',
    '#include <flatbuffers/../flatbuffers/flatbuffers.h>',
    '#include <yaml.h>',
    "void run(const physicell_api::Model& model);",
    "flatbuffers :: Builder* config;",
    "void parse(yaml_parser_t* parser);",
])
def test_configuration_bridges(tmp_path, dependency):
    core = tmp_path / "src/core"
    bridge = core / "bridge/helpers.inl"
    device = core / "simulation/population/kernel.cu"
    bridge.parent.mkdir(parents=True)
    device.parent.mkdir(parents=True)
    device.write_text('#include "bridge/helpers.inl"')
    bridge.write_text(f"/*\n{dependency}\n*/\n" + 'R"(flatbuffers::Table)"')
    assert not list(violations(includes(core)))
    bridge.write_text("\n" + dependency)
    assert any("kernel.cu:1" in issue and "helpers.inl:2" in issue and "PC501" in issue
               and "\nFix: " in issue for issue in violations(includes(core)))


def test_schemas_must_reach_generator_and_model(tmp_path):
    model = tmp_path / "model.fbs"
    other = tmp_path / "other.fbs"
    other.touch()
    model.write_text('// include "other.fbs";')
    issue, = schema_errors(tmp_path, [model, other])
    assert f"{other}:1: PC701" in issue and "\nFix: " in issue
    model.write_text('include "other.fbs";')
    assert not list(schema_errors(tmp_path, [model, other]))
    assert list(schema_errors(tmp_path, [model]))
    nested = tmp_path / "nested/new.fbs"
    nested.parent.mkdir()
    nested.touch()
    other.write_text('include "nested/new.fbs";')
    issue, = schema_errors(tmp_path, [model, other])
    assert str(nested) in issue


def test_unregistered_core_source_diagnostic():
    issue, = source_errors({"simulation/new.cpp": {}}, [], [], "cuda")
    assert "src/core/simulation/new.cpp:1: PC702" in issue
    assert "\nFix: " in issue and "make/engine.mk" in issue


def test_new_system_layers(tmp_path):
    setup = tmp_path / "simulation/immune/setup/prepare.h"
    device = tmp_path / "simulation/immune/device/respond.h"
    setup.parent.mkdir(parents=True)
    device.parent.mkdir()
    setup.write_text('#include "physicell_api/model_generated.h"')
    assert not list(violations(includes(tmp_path)))
    device.write_text('#include "../setup/prepare.h"')
    issue, = violations(includes(tmp_path))
    assert "respond.h:1: PC501" in issue and "prepare.h" in issue and "\nFix: " in issue


@pytest.mark.parametrize(("origin", "allowed", "forbidden"), [
    ("input", "model", "setup"),
    ("model", "model", "storage"),
    ("setup", "model", "device"),
    ("storage", "state", "model"),
    ("device", "device", "storage"),
    ("state", "state", "device"),
])
def test_internal_roles_across_modules(origin, allowed, forbidden):
    owner = f"simulation/alpha/network/{origin}/source.h"
    public = f"simulation/beta/{allowed}/public.h"
    bridge = "simulation/common/bridge.h"
    target = f"simulation/beta/{forbidden}/target.h"
    graph = {owner: {public: 1, bridge: 2}, public: {}, bridge: {}, target: {}}
    assert not list(violations(graph))
    graph[bridge][target] = 3
    issue, = violations(graph)
    assert f"{owner}:2 -> {bridge}:3 -> {target}" in issue
    assert f"{origin}/ cannot depend on {forbidden}/" in issue and "\nFix: " in issue


def test_detail_is_private_to_nearest_parent(tmp_path):
    module = tmp_path / "simulation/network"
    private = module / "detail/helpers/detail/table.h"
    public = module / "detail/helpers/table.h"
    client = tmp_path / "simulation/network_other/client.cpp"
    private.parent.mkdir(parents=True)
    client.parent.mkdir()
    private.touch()
    public.write_text('#include "detail/table.h"')
    (module / "api.h").write_text('#include "detail/helpers/table.h"')
    client.write_text('#include "../network/api.h"')
    assert not list(violations(includes(tmp_path)))

    for caller in (client, module / "api.h"):
        caller.write_text("#include <simulation/network/detail/helpers/detail/table.h>")
        issue, = violations(includes(tmp_path))
        assert f"{caller.name}:1: PC501 private header" in issue
        assert "\nFix: " in issue and "simulation/network/detail/helpers/" in issue
        caller.write_text("")


@pytest.mark.parametrize("storage", ["mark_storage", "mark_storage<>"])
def test_grouped_storage_needs_a_definition_and_live_view(tmp_path, storage):
    path = "src/core/simulation/population/state.h"
    view = tmp_path / path
    view.parent.mkdir(parents=True)
    view.write_text(f"struct gpu_resident_cells {{ {storage} mark; }};")
    owners = []
    assert not list(check_state.violations(path, view.read_text(), owners=owners))
    header = view.parent / "mark.h"
    header.write_text("struct mark_storage {}; struct resident_mark {};")
    issue, = check_state.owner_headers(tmp_path, owners)
    assert "PC401" in issue and "matching resident" in issue
    assert not list(check_state.violations(path, "struct resident_view { resident_mark mark; };", owners=owners))
    assert not list(check_state.owner_headers(tmp_path, owners))
    header.write_text("struct resident_mark {};")
    issue, = check_state.owner_headers(tmp_path, owners)
    assert "PC401" in issue and "mark_storage" in issue
    for loose in ("mark_storage* mark", "device_buffer<real> mark"):
        issue, = check_state.violations(path, f"struct gpu_resident_cells {{ {loose}; }};", owners=owners)
        assert "PC401" in issue


def test_parameter_binding_requires_one_assignment_and_no_row_callbacks(tmp_path):
    setup = tmp_path / "src/core/simulation/population/storage/column_setup.h"
    setup.parent.mkdir(parents=True)
    contract = "void prepare_columns(){ static_assert(ParameterBinding<signal_binding<>>);\n"
    bind = "view.signal = signal_binding<>::bind(program.signal, p.signal);"
    setup.write_text(contract + bind + "\n}")
    assert not list(check_state.check_wiring(tmp_path, ["signal"]))
    for bad in ("// " + bind, bind * 2, bind.replace("signal_binding", "wrong_binding")):
        setup.write_text(contract + bad + "\n}")
        issue, = check_state.check_wiring(tmp_path, ["signal"])
        assert "PC402" in issue and "signal.bind" in issue


@pytest.mark.parametrize(("concept", "lifetime", "end"), [
    ("HostQueue", "population_queue", "drain"),
    ("HostWorkspace", "population_workspace", "reset"),
])
def test_host_owner_needs_a_verified_lifetime(tmp_path, concept, lifetime, end):
    pop = tmp_path / "src/core/simulation/population"
    storage = pop / "storage"
    storage.mkdir(parents=True)
    (pop / "state.h").write_text("struct gpu_resident_cells { scratch_storage<> scratch; };")
    setup = storage / "column_setup.h"
    setup.write_text(f"void prepare_columns(){{ static_assert({concept}<scratch_storage<>>); }}")
    header = storage / "scratch.h"
    definition = f"class scratch_storage {{ using host_lifetime = {lifetime}; void reserve(); void {end}(); }};"

    def errors(source):
        header.write_text(source)
        records, members, _ = check_state.discover(tmp_path)
        methods = check_state.verified_methods(tmp_path, records, members)
        return list(check_state.owner_headers(tmp_path, [(1, "scratch_storage", "scratch")], methods=methods))

    assert not errors(definition)
    for bad in ("class scratch_storage;", definition.replace(lifetime, "unknown"),
                definition.replace("reserve", "unrelated"), definition.replace(end, "unrelated")):
        assert "PC401" in errors(bad)[0]
    setup.write_text("")
    assert "PC401" in errors(definition)[0]


def test_composition_header_counts_storage_and_state():
    owner = "simulation/population/state.h"
    edges = {f"simulation/{role}/dep{i}.h": i + 1 for role in ("state", "storage") for i in range(13)}
    graph = {target: {} for target in edges}
    assert "26 direct project includes" in next(violations(graph | {owner: edges}))


@pytest.mark.parametrize(("owner", "target"), [
    ("population/input/initial_tissue.cpp", "population/setup/initial_tissue.h"),
    ("run/input/settings.cpp", "population/setup/host_random.h"),
    ("cell/input/metabolism/read.cpp", "cell/metabolism/setup/producers.h"),
    ("cell/input/rules/load.cpp", "cell/metabolism/setup/producers.h"),
    ("intracellular/setup/pack.h", "intracellular/device/profile.h"),
    ("field/state/mesh.h", "field/device/mesh/fiber.h"),
])
def test_role_edges_have_no_path_bypass(owner, target):
    target = "simulation/" + target
    assert "cannot depend" in next(violations({"simulation/" + owner: {target: 1}, target: {}}))
