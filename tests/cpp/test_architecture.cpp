#include <numbers>
#include "tools/architecture/schema.h"
#include "tools/architecture/boundaries.h"
#include "tools/architecture/config_examples.h"
#include "tools/architecture/config_python.h"
#include "tools/architecture/links.h"
#include "tools/architecture/records.h"
#include "tools/architecture/simulation.h"
#include "tools/architecture/sites.h"

#include <gtest/gtest.h>
#include <chrono>
namespace
{
using namespace audit;
const string state = pop + "state.h", owners = chem + "owners.h", snapshot = pop + "snapshot.h",
             writer = "io/snapshot/snapshot_cells.cpp";
bool found(const Report& r, const string& s)
{
    return std::ranges::any_of(r.errors, [&](auto& e) { return has(e, s); });
}
string replace(string text, const string& before, const string& after)
{
    return text.replace(text.find(before), before.size(), after);
}

Report inspect(const string& path, const string& src, bool plan = false)
{
    static const Index live(sources("src/core"));
    Index fixture(Files{{path, src}});
    Report r;
    sites(r, live, path, fixture.unit(path), plan);
    if (phases.contains(path) &&
        std::ranges::any_of(fixture.unit(path).functions, [&](auto& fn) { return fn.second == scheduler(path); }))
        Lifecycle{r, fixture}.order(path, scheduler(path), phases.at(path), {}, true);
    records(r, fixture);
    return r;
}
TEST(Architecture, RejectedFragments)
{
    struct Case
    {
        string rule, path, src;
    };
    for (auto& [rule, path, src] : std::vector<Case>{
             {"PC402", move_tail, "auto* ptr = view.memory; (*ptr)++;"},
             {"PC402", division, "auto* ptr = view.memory; ++*ptr;"},
             {"PC403", writer, "auto& a = labels; auto* b = &a; b->insert(i,label);"},
             {"PC203", "simulation/population/timestep.cpp", "void helper(){advance_transport(p);}"},
             {"PC203", "simulation/population/transport/advance.cpp", "void other(){update_hypoxia(space);}"},
             {"PC203", "simulation/population/timestep.cpp",
              "void advance_resident_cells(){advance_plate(p); advance_transport(p); "
              "advance_intracellular_chemistry(p); advance_phenotype(p); advance_mechanics(p);advance_mechanics(p);}"},
             {"PC203", "simulation/population/timestep.cpp",
              "void advance_resident_cells(){advance_plate(p);  advance_intracellular_chemistry(p); "
              "advance_phenotype(p); advance_mechanics(p);}"},
             {"PC203", "simulation/population/timestep.cpp",
              "void advance_resident_cells(){advance_plate(p);  advance_intracellular_chemistry(p); "
              "advance_phenotype(p); advance_mechanics(p);advance_transport(p);}"},
             {"PC401", "simulation/population/state.h", "struct resident_view { real* memory; };"},
             {"PC401", "simulation/population/state.h",
              "struct Base { real* raw; }; struct resident_view : public Base {};"},
             {"PC401", "simulation/population/state.h", "class gpu_resident_cells final : private Storage<int> {};"},
             {"PC402", "simulation/population/lifecycle/removal/relocate.h", "real* ptr = view.memory; ++ptr[i];"},
             {"PC402", "simulation/population/lifecycle/removal/relocate.h", "auto* ptr = view.memory; *ptr = 1;"},
             {"PC402", "simulation/population/lifecycle/removal/relocate.h", "auto* x = view.memory; x[to] = x[from];"},
             {"PC402", "simulation/population/lifecycle/division/daughter.h",
              "auto p = v->data; auto q = p; q[i] += 1;"},
             {"PC403", "io/snapshot/snapshot.cpp", "auto& out = labels; out.emplace_back(name);"},
             {"PC403", "io/snapshot/snapshot.cpp", "auto* out = &labels; out->push_back(label);"},
             {"PC401", "simulation/population/state.h", "struct resident_view { real* pressure; };"},
             {"PC401", "simulation/population/state.h", "struct resident_seed { real radius, memory[3]; };"},
             {"PC401", "simulation/population/state.h", "struct gpu_resident_cells { device_buffer<real> memory{}; };"},
             {"PC401", "simulation/population/snapshot.h", "struct resident_snapshot { std::vector<real> memory; };"},
             {"PC401", "simulation/population_records.h", "struct resident_cell { unsigned int width; };"},
             {"PC401", "simulation/intracellular/state/resident.h",
              "struct resident_chemistry { Kokkos::View<real*> raw; };"},
             {"PC401", "simulation/intracellular/state/owners.h",
              "struct chemistry_state { resident_memory memory; };"},
             {"PC401", "simulation/population/storage/column_setup.h", "view.raw = columns.allocate<real>(slots);"},
             {"PC402", "simulation/population/storage/column_setup.h",
              "view.chemistry.persistent.chromatin.allocate(columns, n, loci, width);"},
             {"PC402", "simulation/population/lifecycle/removal/relocate.h",
              "view.chemistry.persistent.chromatin.relocate(from, to);"},
             {"PC402", "simulation/population/lifecycle/removal/relocate.h", "view.memory[to] = view.memory[from];"},
             {"PC402", "simulation/population/lifecycle/division/daughter.h",
              "view.chemistry.chromatin.states[to * width] = x;"},
             {"PC402", "simulation/population/phenotype/cycle/type_change.h",
              "view.chemistry.persistent.chromatin.row(i)[j] = x;"},
             {"PC402", "simulation/population/output/restart/checkpoint.cpp", "stream.column(view.new_memory, n);"},
             {"PC402", "simulation/population/output/restart/checkpoint.cpp",
              "stream.tagged_column(tag, label, view.memory, n);"},
             {"PC402", "simulation/population/output/capture/snapshot.cpp", "download_bytes(dest, owner.raw, bytes);"},
             {"PC403", "io/snapshot/snapshot.cpp", "add(\"hypoxia_memory\", \"none\", 1);"},
             {"PC403", "io/snapshot/snapshot.cpp", "add(prefix + dynamic(i), units, 1);"},
             {"PC403", "io/snapshot/snapshot_cells.cpp", "value(snapshot.metabolic_rates[slot]);"},
             {"PC403", "io/snapshot/snapshot_cells.cpp", "value(snapshot.new_memory[slot]);"},
             {"PC403", "io/snapshot/snapshot.cpp",
              "Snapshot_Observations observations{s}; observations.visit<observation_group::expression>(label);"}})
    {
        SCOPED_TRACE(src);
        auto r = inspect(path, "\n" + src);
        EXPECT_TRUE(found(r, rule));
        EXPECT_TRUE(found(r, "\nFix: "));
        EXPECT_TRUE(inspect(path, "// " + src + "\n/*" + src + "*/ R\"cpp(" + src + ")cpp\"").errors.empty());
    }
}
TEST(Architecture, Delegation)
{
    for (auto& [path, src] : std::vector<std::pair<string, string>>{
             {"simulation/population/lifecycle/removal/relocate.h", "real* ptr = view.memory; consume(ptr[i] + 1);"},
             {"simulation/population/output/capture/snapshot.cpp", "auto* dst = staging.data(); dst[i] = x;"},
             {"simulation/population/timestep.cpp",
              "void advance_resident_cells(){advance_plate(p); advance_transport(p); "
              "advance_intracellular_chemistry(p); advance_phenotype(p); advance_mechanics(p);}"},
             {"simulation/population/transport/advance.cpp",
              "void advance_transport(){ exchange_metabolites(p); update_atp(p); update_biosynthesis(p); "
              "update_hypoxia(p); }"},
             {"simulation/population/phases.h", "void advance_transport(gpu_resident_cells&, real, bool);"},
             {"simulation/intracellular/state/owners.h",
              "struct chemistry_state { resident_memory memory; }; using chemistry_owners = "
              "state_members<chemistry_state, &chemistry_state::memory>;"},
             {"simulation/population/output/restart/checkpoint.cpp", "owner.checkpoint(stream, n);"},
             {"io/snapshot/observations.h", "visit(\"hypoxia_memory\", \"none\", read);"},
             {"simulation/population/transport/advance.cpp", "profile(\"hypoxia_memory\");"}})
    {
        SCOPED_TRACE(src);
        auto fixture = src;
        if (path == owners)
            fixture = "struct resident_memory {};" + src;
        EXPECT_TRUE(inspect(path, fixture).errors.empty());
    }
}
TEST(Architecture, PrivateState)
{
    for (auto& path : {tick, division, contacts})
        for (auto& stmt :
             Words{"auto* alias = view.custom_data.values; alias[i] = 3;",
                   "view.custom_data.row(slot)[component] *= 2;", "view.rule_state.rates_at(slot)[column] = result;",
                   "auto* alias = view.rule_state.contacts_at(slot); ++alias[i];",
                   "view.lineage.ancestry[i].generation++;", "view.lineage[i].generation++;",
                   "view.lineage.record(event);", "p.lineage_events.events[i] = event;",
                   "auto& q = p.lineage_events; q.count++;", "p.lineage_events.reserve(n);"})
            EXPECT_TRUE(found(inspect(path, "void phase(){" + stmt + "}"), "PC402")) << stmt;
}
TEST(Architecture, UnregisteredWriter)
{
    for (auto& stmt :
         Words{"auto bypass = value;", "value(read(slot));", "labels.push_back(label);", "output.add(name, units);",
               "output[index++] = datum;", "std::copy_n(values, count, output.data());",
               "buffer_array(snapshot.orientation(slot), 3);", "buffer_array(entry.data(), entry.size());",
               "buffer_array(snapshot.custom_values.data(), width);", "Row_Buffer other{output, labels, index};",
               "observations.visit<observation_group::custom>(other);"})
        EXPECT_TRUE(found(inspect(writer, "void write_cell_snapshot_column(){\n" + stmt + "}"), ":2: PC403")) << stmt;
}
TEST(Architecture, ChemistryOperations)
{
    for (auto& [fn, op] : Files{{"replication_forks.renew(from, to, forks, seed, birth)", "divide"},
                                {"replication_forks.unload(from, forks, pools)", "divide"},
                                {"replication_forks.reverse_partition(forks, seed, birth)", "divide"},
                                {"replication.checkpoint_error(stream, count)", "checkpoint"},
                                {"mitosis.enter(slot, entry)", "enter_phase"},
                                {"removal_ledger.inventory(slot, type)", "record_removal"},
                                {"checkpoints.stop(slot)", "stop_cycle"}})
    {
        auto src = "void " + op + "(){persistent." + fn + ";}";
        EXPECT_TRUE(inspect(resident, src).errors.empty()) << src;
        EXPECT_TRUE(found(inspect(resident, replace(src, "void ", "void wrong_")), "PC402"));
    }
}
Report graph(const Graph& g)
{
    Report r;
    boundaries(r, g);
    return r;
}
Report dependencies(const Files& f)
{
    Report r;
    boundaries(r, includes(r, f));
    return r;
}
TEST(Boundaries, TransitiveMechanisms)
{
    struct Case
    {
        string owner, dep, message;
    };
    string bridge = "simulation/precision.h";
    for (auto& [a, b, msg] : std::vector<Case>{
             {"simulation/immune/model/signals.h", "simulation/immune/device/run.h", "model declarations"},
             {"simulation/intracellular/model/network.h", "simulation/intracellular/input/read.h",
              "model declarations"},
             {"simulation/intracellular/records/reaction.h", "simulation/intracellular/state/resident.h",
              "local mechanisms"},
             {"simulation/mechanics/contact/forces.h", "simulation/mechanics/population/contacts/pair_geometry.h",
              "local mechanisms"},
             {"simulation/cell/rules/evaluate.h", "simulation/cell/rules/setup/pack.h", "local mechanisms"},
             {"simulation/cell/metabolism/oxidation.h", "simulation/cell/metabolism/setup/pack.h", "local mechanisms"},
             {"simulation/intracellular/state/resident.h", "simulation/intracellular/setup/layout.h",
              "resident storage"},
             {"simulation/field/device.h", "simulation/mechanics/motion/movement.h", "field code"}})
    {
        auto r = graph({{a, {{bridge, 1}}}, {bridge, {{b, 2}}}});
        EXPECT_TRUE(found(r, msg)) << a;
        EXPECT_TRUE(found(r, a + ":1 -> " + bridge + ":2 -> " + b));
    }
}
TEST(Boundaries, RoleEdges)
{
    for (auto& [a, b] : Files{{"population/input/initial_tissue.cpp", "population/setup/initial_tissue.h"},
                              {"run/input/settings.cpp", "population/setup/host_random.h"},
                              {"cell/input/metabolism/read.cpp", "cell/metabolism/setup/producers.h"},
                              {"cell/input/rules/load.cpp", "cell/metabolism/setup/producers.h"},
                              {"intracellular/setup/pack.h", "intracellular/device/profile.h"},
                              {"field/state/mesh.h", "field/device/mesh/fiber.h"}})
        EXPECT_TRUE(found(graph({{"simulation/" + a, {{"simulation/" + b, 1}}}}), "cannot depend")) << a;
    struct Case
    {
        string from, allowed, forbidden;
    };
    for (auto& [from, allowed, forbidden] : std::vector<Case>{{"input", "model", "setup"},
                                                              {"model", "model", "storage"},
                                                              {"setup", "model", "device"},
                                                              {"storage", "state", "model"},
                                                              {"device", "device", "storage"},
                                                              {"state", "state", "device"}})
    {
        string a = "simulation/alpha/network/" + from + "/source.h", b = "simulation/beta/" + forbidden + "/target.h",
               bridge = "simulation/common/bridge.h";
        Graph g{{a, {{bridge, 2}, {"simulation/beta/" + allowed + "/public.h", 1}}}};
        EXPECT_TRUE(graph(g).errors.empty());
        g[bridge][b] = 3;
        EXPECT_TRUE(found(graph(g), a + ":2 -> " + bridge + ":3 -> " + b));
        EXPECT_TRUE(found(graph(g), from + "/ cannot depend on " + forbidden + "/"));
    }
}
TEST(Boundaries, ConfigurationBridges)
{
    for (auto& dep : Words{"#include \"../../generated/cpp/physicell_api/model_generated.h\"",
                           "#include <src/generated/cpp/physicell_api/model_generated.h>",
                           "#include \"../../../third_party/flatbuffers/include/flatbuffers/flatbuffers.h\"",
                           "#include <flatbuffers/../flatbuffers/flatbuffers.h>", "#include <yaml.h>",
                           "void run(const physicell_api::Model& model);", "flatbuffers :: Builder* config;",
                           "void parse(yaml_parser_t* parser);"})
    {
        Files files{{pop + "kernel.cu", "#include \"bridge/helpers.inl\""},
                    {"bridge/helpers.inl", "/*" + dep + "*/ R\"(flatbuffers::Table)\""}};
        EXPECT_TRUE(dependencies(files).errors.empty());
        files["bridge/helpers.inl"] = "\n" + dep;
        EXPECT_TRUE(found(dependencies(files), "kernel.cu:1 -> bridge/helpers.inl:2")) << dep;
    }
}
Report device(const string& src, string path = "simulation/example.h")
{
    Report r;
    simulation(r, path, Tokens(src));
    return r;
}
TEST(Simulation, Kinetics)
{
    for (auto& s :
         Words{"real decay_per_min{.25f};", "p.decay_per_min = BioFVM::real(1e-3);",
               "const double binding_per_mM_min = 1;", "real substrate_km_mM = real{2.0};", "p.off_per_min = -0.02;"})
        EXPECT_TRUE(found(device(s), "PC003")) << s;
    EXPECT_TRUE(device(R"(real decay_per_min{}, growth_per_min{0.0f};
double association_per_mM_min = -0e-4; p.oxygen_km_mM = real(0);
p.speed_per_min = 60 * speed; p.rate_per_min = real{0.5} * rate;
p.rate_per_min = real(config.rate_per_min); constexpr real pi = 3.14159;)")
                    .errors.empty());
}
TEST(Simulation, DeviceRules)
{
    for (auto& [expr, rule] : Files{{"std::ofstream file", "PC502"},
                                    {"fopen(\"report\", \"w\")", "PC502"},
                                    {"std::filesystem::exists(file)", "PC502"},
                                    {"return sqrtf(rate)", "PC503"},
                                    {"unsigned int slot = i", "PC503"},
                                    {"std::uint32_t daughter_slot = i", "PC503"},
                                    {"real activation_per_min = 1", "PC003"}})
        EXPECT_TRUE(found(device("KOKKOS_FUNCTION void run(cell_slot i){\n" + expr + ";}"), ":2: " + rule)) << expr;
    for (auto& expr : Words{"std::cout << x", "std :: cerr << x", "printf(\"value\")"})
    {
        for (string path : {"simulation/device/step.inl", "simulation/helper.cuh"})
            EXPECT_TRUE(found(device(expr, path), "PC502"));
        EXPECT_TRUE(found(device("KOKKOS_LAMBDA(int i){" + expr + ";}"), "PC502"));
        EXPECT_TRUE(device("void host(){" + expr + ";}").errors.empty());
    }
    for (string annotation : {"PC_HOST_DEVICE", "KOKKOS_INLINE_FUNCTION", "KOKKOS_FUNCTION", "KOKKOS_LAMBDA"})
    {
        auto r =
            device(annotation +
                   " (real x){\nif(x>0){return std::sqrt(x);}\nreturn expf(x);} double host(){return std::sqrt(x);}");
        EXPECT_EQ(r.errors.size(), 2u);
        EXPECT_TRUE(found(r, ":2: PC503"));
        EXPECT_TRUE(found(r, ":3: PC503"));
    }
    EXPECT_TRUE(device(R"code(PC_HOST_DEVICE real declared(real x);
double host(double x){return std::pow(x,2);}
KOKKOS_LAMBDA(real x){ /* } std::sqrt(x); */ // decay_per_min = 2;
const char brace='}'; log(R"msg(" } rate_per_min = 1; expf(x);)msg");
return std::isfinite(x)?Kokkos::sqrt(x) : ::exp(x);})code")
                    .errors.empty());
}

TEST(Boundaries, PrimitivesAndCycles)
{
    const string leaf = "simulation/primitives/regulation/response.h", helper = "simulation/primitives/helper.h";
    Files files{{leaf, "#include \"simulation/precision.h\""},
                {"simulation/precision.h", "#include <limits>"},
                {resident, ""},
                {helper, ""}};
    EXPECT_TRUE(dependencies(files).errors.empty());
    for (auto& dep :
         Words{"\"" + resident + "\"", "\"../../intracellular/state/resident.h\"", "<simulation/primitives/helper.h>"})
    {
        files[leaf] = "#include " + dep;
        files[helper] = has(dep, "helper") ? "#include \"" + resident + "\"" : "";
        EXPECT_TRUE(found(dependencies(files), leaf + ":1"));
    }
    files[leaf] = "#include <Kokkos_Core.hpp>";
    EXPECT_TRUE(found(dependencies(files), "Kokkos_Core"));
    files[leaf] = "#include \"" + leaf + "\"";
    EXPECT_TRUE(found(dependencies(files), "cycle"));
    files[leaf] = "#include \"../helper.h\"";
    files[helper] = "#include \"" + leaf + "\"";
    EXPECT_TRUE(found(dependencies(files), "cycle"));
    EXPECT_TRUE(found(
        graph({{"io/checkpoint/archive.h", {{"io/helper.h", 4}}}, {"io/helper.h", {{"simulation/feature.h", 7}}}}),
        "io/helper.h:7: PC402"));
}
TEST(Boundaries, LoaderAndRuntime)
{
    for (string dep : {"physicell_api/model_generated.h", "flatbuffers/flatbuffers.h", "yaml.h"})
    {
        Files files{{"io/input/adapter.h", "#include <" + dep + ">"}};
        EXPECT_TRUE(dependencies(files).errors.empty());
        files[pop + "advance.cpp"] = "#include \"io/input/adapter.h\"";
        EXPECT_TRUE(found(dependencies(files), dep));
    }
    EXPECT_TRUE(found(dependencies({{"simulation/run/input/settings.cpp", "#include <yaml.h>"}}), "libyaml"));
    EXPECT_TRUE(found(dependencies({{"simulation/immune/device/respond.h", "#include \"../setup/prepare.h\""},
                                    {"simulation/immune/setup/prepare.h", ""}}),
                      "respond.h:1: PC501"));
    for (string src : {"#include <cuda.h>", "__device__ void run(){}", "sycl::queue q;", "cudaMalloc();",
                       "threadIdx.x;", "__SYCL_DEVICE_ONLY__"})
        EXPECT_TRUE(found(dependencies({{"simulation/kernel.h", src}}), "PC501")) << src;
    EXPECT_TRUE(found(dependencies({{"gpu/test.h", "#include \"simulation/feature.h\""}, {"simulation/feature.h", ""}}),
                      "GPU runtime"));
}
TEST(Boundaries, NearestDetailParent)
{
    string root = "simulation/network/", detail = root + "detail/helpers/detail/table.h", api = root + "api.h",
           client = "simulation/network_other/client.cpp";
    Files f{{detail, ""},
            {root + "detail/helpers/table.h", "#include \"detail/table.h\""},
            {api, "#include \"detail/helpers/table.h\""},
            {client, "#include \"../network/api.h\""}};
    EXPECT_TRUE(dependencies(f).errors.empty());
    for (auto& path : {api, client})
    {
        auto bad = f;
        bad[path] = "#include <" + detail + ">";
        EXPECT_TRUE(found(dependencies(bad), "private header outside its owner " + root + "detail/helpers/"));
    }
}
TEST(Boundaries, HeaderBudget)
{
    for (auto& path : Words{"simulation/new.h", state})
    {
        int limit = path == state ? 25 : 20;
        Files f;
        for (int i = 0; i <= limit; ++i)
        {
            auto dep = "simulation/"s + (i % 2 ? "state/" : "storage/") + to_string(i) + ".h";
            f[dep] = "";
            f[path] += "#include \"" + dep + "\"\n";
            if (i == limit - 1)
                EXPECT_TRUE(dependencies(f).errors.empty());
        }
        EXPECT_TRUE(found(dependencies(f), to_string(limit + 1) + " direct project includes"));
        f[path + ".cpp"] = f[path];
        f.erase(path);
        EXPECT_TRUE(dependencies(f).errors.empty());
    }
}
TEST(Boundaries, Schemas)
{
    Files f{{"model.fbs", "// include \"other.fbs\";"}, {"other.fbs", ""}};
    auto check = [&]()
    {
        Report r;
        schemas(r, f);
        return r;
    };
    EXPECT_TRUE(found(check(), "other.fbs:1: PC701"));
    f["model.fbs"] = "include \"other.fbs\";";
    EXPECT_TRUE(check().errors.empty());
    f["other.fbs"] = "include \"nested/new.fbs\";";
    f["nested/new.fbs"] = "";
    EXPECT_TRUE(found(check(), "nested/new.fbs:1: PC701"));
}
TEST(Boundaries, Registration)
{
    for (string backend : {"cuda", "sycl"})
    {
        Words cpu, gpu;
        Files files;
        for (string path : {"immune/setup/pack", "intracellular/input/read_network", "intracellular/setup/pack_network",
                            "mechanics/input/read", "field/setup/pack", "field/host/mesh",
                            "population/setup/population", "cell/metabolism/setup/pack", "cell/rules/setup/pack"})
            cpu.push_back("src/core/simulation/" + path + ".cpp");
        for (string path : {"immune/device/step", "immune/population/run", "intracellular/population/advance",
                            "mechanics/population/advance", "field/device/diffusion/advance", "population/timestep"})
            gpu.push_back("src/core/simulation/" + path + ".cpp");
        gpu.push_back("src/core/gpu/" + backend + "/context.cpp");
        auto other = "src/core/gpu/"s + (backend == "cuda" ? "sycl" : "cuda") + "/context.cpp";
        files[other.substr(9)] = "";
        for (auto list : {cpu, gpu})
            for (auto& path : list)
                files[path.substr(9)] = "";
        auto check = [&](Words h, Words d)
        {
            Report r;
            registration(r, files, h, d, backend);
            return r;
        };
        EXPECT_TRUE(check(cpu, gpu).errors.empty());
        EXPECT_TRUE(found(check({}, gpu), "PC702"));
        EXPECT_TRUE(found(check(gpu, cpu), "wrong host/device"));
        for (string ext : {".cpp", ".cu", ".cc", ".cxx"})
        {
            string path = "simulation/new" + ext;
            files[path] = "";
            EXPECT_TRUE(found(check(cpu, gpu), path + ":1: PC702"));
            cpu.push_back("src/core/" + path);
            EXPECT_TRUE(check(cpu, gpu).errors.empty());
            cpu.pop_back();
            files.erase(path);
        }
        cpu.push_back(other);
        EXPECT_TRUE(found(check(cpu, gpu), other));
        cpu.back() = cpu.front();
        EXPECT_TRUE(found(check(cpu, gpu), "listed 2"));
    }
}
class Repository : public testing::Test
{
  protected:
    fs::path root = fs::temp_directory_path() /
                    ("architecture-" + to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    void SetUp() override
    {
        ASSERT_TRUE(fs::create_directory(root));
    }
    void TearDown() override
    {
        fs::remove_all(root);
    }
};
TEST_F(Repository, PythonExamples)
{
    auto dir = root / "examples/glioblastoma";
    fs::create_directories(dir / "nested");
    std::ofstream(dir / "model.yaml") << "";
    std::ofstream(dir / "model.py") << "";
    Report r;
    examples(r, root);
    EXPECT_TRUE(r.errors.empty());

    const Names rejected = {"prepare.py", "view.py", "summarize.py", "model.ipynb", "nested/model.py",
                            "nested/helper.py", "nested/analysis.ipynb"};
    for (const auto& name : rejected)
        std::ofstream(dir / name) << "";
    std::ofstream(dir / "nested/model.yaml") << "";
    std::ofstream(root / "examples/model.yaml") << "";
    std::ofstream(root / "examples/model.py") << "";
    fs::create_directory(root / "examples/unpaired");
    std::ofstream(root / "examples/unpaired/model.py") << "";
    examples(r, root);
    EXPECT_EQ(r.errors.size(), rejected.size() + 2);
    for (const auto& name : rejected)
        EXPECT_TRUE(found(r, "examples/glioblastoma/" + name + ":1: PC703"));
    EXPECT_TRUE(found(r, "examples/model.py:1: PC703"));
    EXPECT_TRUE(found(r, "examples/unpaired/model.py:1: PC703"));
}
TEST_F(Repository, TestRegistration)
{
    auto dir = root / "tests/cpp";
    fs::create_directories(dir / "components");
    for (auto path : {"components/components.cpp", "schema_reader.cpp", "helper.h", "components/test_one.cpp"})
        std::ofstream(dir / path) << "";
    Report r;
    test_registration(r, root, {"components/test_one.cpp"});
    EXPECT_TRUE(r.errors.empty());
    test_registration(r, root, {"test_one.cpp", "components/test_one_extra.cpp"});
    EXPECT_TRUE(found(r, "tests/cpp/components/test_one.cpp:1: PC704"));
}
TEST_F(Repository, RetiredLedger)
{
    auto path = root / "scripts/architecture_legacy.json";
    fs::create_directory(path.parent_path());
    auto check = [&]()
    {
        Report r;
        retirement(r, root);
        return r;
    };
    EXPECT_TRUE(check().errors.empty());
    for (string contents : {"", "{}", "invalid", "{\"PC401\":{}}"})
    {
        std::ofstream(path) << contents;
        EXPECT_TRUE(found(check(), "scripts/architecture_legacy.json:1: PC601"));
    }
    fs::remove(path);
    fs::create_symlink("missing", path);
    EXPECT_TRUE(found(check(), "PC601"));
    fs::remove(path);
    for (string name : {"tools/architecture_legacy.json", "tools/architecture/nested/architecture_legacy.json"})
    {
        fs::create_directories((root / name).parent_path());
        std::ofstream(root / name) << "";
        EXPECT_TRUE(found(check(), name + ":1: PC601"));
    }
}
TEST_F(Repository, MixedCaseMarkdownAndClosingHashes)
{
    std::ofstream(root / "Guide.Md") << "# Results ###\n# C#\n[broken](missing.md)\n";
    std::ofstream(root / "README.md") << "[results](Guide.Md#results) [language](Guide.Md#c) [bad](Guide.Md#missing)\n";
    Report report;
    links_check(report, root, {"README.md", "Guide.Md"});
    EXPECT_EQ(report.errors, (Words{"Guide.Md:3 missing target missing.md", "README.md:1 missing heading Guide.Md#missing"}));
}

TEST_F(Repository, LinksAndCitations)
{
    string data = "docs/benchmarks/run/runs.csv", guide = "docs/user guide.md";
    fs::create_directories((root / data).parent_path());
    std::ofstream(root / data) << "precision\n";
    std::ofstream(root / guide) << "# Results!\n# Results!\n";
    auto check = [&]()
    {
        Report r;
        links_check(r, root, {data, guide, "README.md"});
        return r.errors;
    };
    std::ofstream(root / "README.md")
        << "[valid](docs/user%20guide.md#results-1)\n[missing](docs/no.md)\n[wrong](docs/"
           "user%20guide.md#result)\n`[ignored](missing)`\n~~~python\n[ignored](missing)\n~~~\n";
    EXPECT_EQ(check(),
              (Words{"README.md:2 missing target docs/no.md", "README.md:3 missing heading docs/user%20guide.md#result",
                     "Uncited benchmark file " + data}));
    std::ofstream(root / "README.md") << "[data](" << data << ")\n[section](docs/user%20guide.md#results)\n";
    EXPECT_TRUE(check().empty());
    fs::remove(root / guide);
    EXPECT_EQ(check(), Words{"README.md:2 missing target docs/user%20guide.md#results"});
}
Report composition(const Files& f)
{
    Report r;
    records(r, Index(f));
    return r;
}
TEST(Ownership, HeadersAndStorage)
{
    string feature = "simulation/signaling/state/signals.h";
    for (string type : {"signals_storage", "signals_storage<>"})
    {
        Files f{{state, "struct gpu_resident_cells{" + type + " signals;};"},
                {feature, "struct signals_storage{};struct resident_signals{};"}};
        EXPECT_TRUE(found(composition(f), "PC401"));
        f[state] += "struct resident_view{resident_signals signals;};";
        EXPECT_TRUE(composition(f).errors.empty());
        f[feature] = "struct resident_signals{};";
        EXPECT_TRUE(found(composition(f), "signals_storage"));
        f[state] = "struct resident_view{resident_signals signals;};";
        f.erase(feature);
        EXPECT_TRUE(found(composition(f), "resident_signals"));
        f[feature] = "// separate\nstruct resident_signals{};";
        f[state] = "//resident_signals signals;";
        EXPECT_TRUE(found(composition(f), "signals.h:2: PC401"));
    }
    auto r = inspect(state, "struct gpu_resident_cells {cell_slot count;\ncell_slot count;};");
    EXPECT_EQ(r.errors.size(), 2u);
    EXPECT_TRUE(found(r, ":2: PC401"));
}
TEST(Ownership, HostLifetime)
{
    for (auto& [contract, end] : Files{{"HostQueue", "drain"}, {"HostWorkspace", "reset"}})
    {
        auto lifetime = end == "drain" ? "population_queue"s : "population_workspace"s;
        string header = pop + "scratch.h";
        Files f{{state, "struct gpu_resident_cells{scratch_storage<> scratch;};"},
                {setup, "void prepare_columns(){static_assert(" + contract + "<scratch_storage<>>);}"}};
        auto src = "class scratch_storage{using host_lifetime=" + lifetime + ";void reserve();void " + end + "();};";
        f[header] = src;
        EXPECT_TRUE(composition(f).errors.empty());
        for (auto& bad : Words{"class scratch_storage;", replace(src, lifetime, "unknown"),
                               replace(src, "reserve", "other"), replace(src, end, "other")})
        {
            f[header] = bad;
            EXPECT_TRUE(found(composition(f), "PC401"));
        }
        f[header] = src;
        f.erase(setup);
        EXPECT_TRUE(found(composition(f), "PC401"));
    }
}
TEST(Ownership, SnapshotPairs)
{
    Files f{{state, "struct resident_view{resident_immune_view immune;};"},
            {owners, R"(
struct immune_record{}; struct captured_history{};
struct resident_immune_view{using snapshot_type=immune_record;};
struct resident_history{using snapshot_type=captured_history;};
struct chemistry_state{resident_history history;};
using chemistry_owners=state_members<chemistry_state,&chemistry_state::history>;)"},
            {snapshot, "struct resident_snapshot{immune_record immune;captured_history history;};"}};
    EXPECT_TRUE(composition(f).errors.empty());
    for (auto& change :
         Words{"immune_record history;", "captured_history orphan;", "resident_history_snapshot history;", ""})
    {
        auto bad = f;
        bad[snapshot] = replace(f[snapshot], "captured_history history;", change);
        EXPECT_TRUE(found(composition(bad), "PC401"));
    }
    auto bad = f;
    bad[snapshot] += "struct resident_orphan_snapshot{};";
    EXPECT_TRUE(found(composition(bad), "orphaned snapshot"));
    f[owners] = replace(f[owners], "struct captured_history{};", "");
    EXPECT_TRUE(found(composition(f), "definition of captured_history"));
}
TEST(Ownership, WorkspaceProjectionAndFrames)
{
    string header = pop + "workspace.h";
    Files f{{state, "struct gpu_resident_cells{surface_workspace surface;projection_range projection;};"},
            {header, "struct surface_workspace{using snapshot_type=observation;void reserve();void apply();};struct "
                     "observation{};struct projection_range{void publish();void invalidate();void validate();};"},
            {snapshot, "struct resident_snapshot{observation surface;};"}};
    EXPECT_TRUE(composition(f).errors.empty());
    for (string part : {"publish", "validate", "invalidate", "reserve", "apply", "snapshot_type"})
    {
        auto bad = f;
        bad[header] = replace(f[header], part, "missing");
        EXPECT_TRUE(found(composition(bad), "PC401"));
    }
    f[state] = replace(f[state], " surface;", " data;");
    EXPECT_TRUE(found(composition(f), "PC401"));
    Index live(sources("src/core"));
    for (string name : {"records", "imported", "field", "projection"})
    {
        auto type = "snapshot_" + name;
        EXPECT_EQ(live.snapshots.at(name), type);
        auto file = live.record(type).path;
        auto src = read("src/core/" + file);
        auto pos = src.find("struct " + type);
        ASSERT_NE(pos, string::npos);
        src.replace(pos, ("struct " + type).size(), "struct missing");
        Index incomplete(Files{{file, src}});
        EXPECT_FALSE(incomplete.snapshots.contains(name));
    }
}
TEST(Ownership, PackedRows)
{
    auto path = pop + "storage/cycle.h";
    string src =
        "struct resident_cell_state:resident_cell_attributes{static constexpr auto role=packed_role::live;real "
        "elapsed;};static_assert(PackedRow<resident_cell_state,packed_role::live,40>);";
    EXPECT_TRUE(inspect(path, src).errors.empty());
    for (auto& bad : Words{src.substr(0, src.find("static_assert")), replace(src, "live", "capture"),
                           replace(src, "elapsed;", "elapsed;real memory;"),
                           replace(src, "elapsed;", "elapsed;device_buffer<real> data;")})
        EXPECT_TRUE(found(inspect(path, bad), "PC401"));
    path = pop + "snapshot_records.h";
    src = "struct resident_snapshot_volume{real "
          "total,nuclear,fluid;};static_assert(SnapshotTransport<resident_snapshot_volume,3,false>);";
    EXPECT_TRUE(inspect(path, src).errors.empty());
    for (auto& bad : Words{"fluid[3]", "*fluid", "fluid,memory"})
        EXPECT_TRUE(found(inspect(path, replace(src, "fluid", bad)), "PC401"));
    EXPECT_TRUE(found(inspect(path, replace(src, "3,false", "4,false")), "PC401"));
}
TEST(Ownership, BindingScope)
{
    auto header = pop + "memory.h";
    Files f{{state, "struct resident_view{resident_memory memory;};"},
            {setup, "void "
                    "prepare_columns(){static_assert(ColumnBinding<memory_binding,column_storage,cell_slot>);view."
                    "memory=memory_binding::bind(required,columns,slots);}"},
            {header, "struct resident_memory{};template<class View>struct column_binding{using view_type=View;};using "
                     "memory_binding=column_binding<resident_memory>;"}};
    EXPECT_TRUE(Index(f).verified("column_binding", "bind"));
    auto bad = f;
    bad[header] = replace(f[header], "<resident_memory>", "<other>");
    EXPECT_FALSE(Index(bad).verified("column_binding", "bind"));
    bad = f;
    bad[setup] = replace(f[setup], "view.memory", "view.other");
    EXPECT_FALSE(Index(bad).verified("column_binding", "bind"));
    f[header] = "struct resident_memory{using packed_type=volume_state;using capture_type=volume_capture;};struct "
                "memory_binding{using view_type=resident_memory;};struct volume_state{};struct volume_capture{};";
    f[setup] = replace(f[setup], "ColumnBinding", "PlacementBinding");
    f[state] += "struct resident_cell_state{volume_state memory;};struct resident_cell{volume_capture memory;};";
    EXPECT_TRUE(composition(f).errors.empty());
    bad = f;
    bad[setup] = replace(f[setup], "PlacementBinding", "UnverifiedBinding");
    EXPECT_TRUE(found(composition(bad), "PC401"));
    bad = f;
    bad[state] = replace(f[state], "volume_state memory", "volume_state other");
    EXPECT_TRUE(found(composition(bad), "PC401"));
}
TEST(Ownership, Allocations)
{
    auto path = pop + "setup.cpp";
    string core =
        "void initialize_columns(){auto* cells=p.execution.columns.allocate<resident_cell_state>(plan.capacity);}";
    EXPECT_TRUE(inspect(path, core).errors.empty());
    for (auto& bad : Words{replace(core, "cells", "memory"), replace(core, "resident_cell_state", "real"),
                           replace(core, "capacity", "capacity,false,width")})
        EXPECT_TRUE(found(inspect(path, bad), "PC401"));
    EXPECT_TRUE(found(inspect(pop + "other.cpp", core), "PC401"));
    for (auto& file :
         Words{path, setup, pop + "setup/packing.cpp", pop + "storage/profiles/setup.h", pop + "other.cpp"})
        for (string raw : {"columns.template allocate<real>(slots)", "p.columns.allocate<real>(capacity)"})
            EXPECT_TRUE(found(inspect(file, "void initialize_columns(){auto* raw=" + raw + ";}"), "PC401"));
    string binder =
        "struct custom_data_binding{void bind(){if(input.enabled())view.rows=columns.allocate<real>(slots);}};";
    EXPECT_TRUE(inspect(pop + "storage/custom_data.h", binder).errors.empty());
    for (auto& bad :
         Words{replace(binder, "custom_data_binding", "other_binding"), replace(binder, "bind()", "other()")})
        EXPECT_TRUE(found(inspect(path, bad), "PC401"));
}
TEST(Ownership, PrivateAccess)
{
    string valid = "void prepare(const Population_Setup& initial){if(initial.plate.front().vertical){}}";
    EXPECT_TRUE(inspect(pop + "setup.cpp", valid).errors.empty());
    for (auto& bad :
         Words{replace(valid, "initial.plate", "view.plate"), replace(valid, "Population_Setup", "resident_view"),
               valid + "void phase(){initial.plate.front().vertical;}"})
        EXPECT_TRUE(found(inspect(pop + "setup.cpp", bad), "PC402"));
    valid = "void generate(){gpu_cell_location p{};p.position[i]=x;}";
    EXPECT_TRUE(inspect(init, valid).errors.empty());
    for (auto& bad : Words{replace(valid, "p.position", "view.p.position"),
                           replace(valid, "gpu_cell_location p{};", "auto& p=view.locations[i];"),
                           replace(valid, "p{};", "p;"), replace(valid, "p{};", "p{};}void next(){")})
        EXPECT_TRUE(found(inspect(init, bad), "PC402"));
    Index a(Files{{state, "struct resident_view{resident_memory history;};"},
                  {pop + "memory.h", "struct resident_memory{using snapshot_type=memory_record;};"}});
    for (string stmt : {"auto* p=view.history.rows;", "view.history.at(slot)[i]++;", "view.history[slot].value=0;"})
    {
        Report r;
        sites(r, a, move_tail, Unit(stmt));
        EXPECT_TRUE(found(r, "PC402"));
    }
}
TEST(Wiring, RegisteredOwners)
{
    Files f{
        {owners,
         R"(struct resident_mark{static constexpr bool changes_type=true;static constexpr bool retains_genome=true;};
struct chemistry_state{resident_mark mark;};using chemistry_owners=state_members<chemistry_state,&chemistry_state::mark>;)"},
        {change, "void resident_change_type(){view.chemistry.persistent.mark.change_type();}"},
        {restart, "void chemistry(){state.persistent.mark.check_format();}"},
        {capture, "void capture_resident_cells(){chemistry.persistent.mark.capture();}"},
        {setup, "void "
                "prepare_columns(){static_assert(ColumnBinding<mark_binding,column_storage,cell_slot>);view.chemistry."
                "persistent.mark=mark_binding::bind(required,columns,slots);}"}};
    for (string op : {"seed", "divide", "relocate", "retain_genome", "checkpoint"})
        f[resident] += "void " + op + "()const{persistent.mark." + op + "();}";
    auto check = [](const Files& files)
    {
        Index a(files);
        Report r;
        Lifecycle{r, a}.chemical("mark", a.chemistry.at("mark"));
        return r;
    };
    EXPECT_TRUE(check(f).errors.empty());
    for (auto& [path, src] : f)
    {
        if (path == owners)
            continue;
        for (auto& body : Words{"", src + src, replace(src, "void ", "void wrong_")})
        {
            auto bad = f;
            bad[path] = body;
            EXPECT_TRUE(found(check(bad), "PC402")) << path;
        }
    }
    for (string forbidden : {"using storage_type=empty;", "void bind(){upload_table(b,profiles);}"})
    {
        auto bad = f;
        bad[setup] += "struct mark_binding{" + forbidden + "};";
        EXPECT_TRUE(found(check(bad), "PC401"));
    }
    f[owners] = replace(f[owners], "changes_type=true", "changes_type=false;static constexpr bool tagged_format=false");
    f[change] = "";
    f[restart] = "";
    EXPECT_TRUE(check(f).errors.empty());
    for (string op : {"checkpoint", "retain_genome"})
    {
        auto bad = f;
        bad[resident] = replace(f[resident], "persistent.mark." + op + "();", "");
        EXPECT_TRUE(found(check(bad), "mark." + op));
    }
}
TEST(Wiring, SharedTransitions)
{
    Files f;
    for (auto& [path, op] : Files{{setup, "allocate"},
                                  {seed, "seed"},
                                  {division, "inherit"},
                                  {move_tail, "relocate"},
                                  {change, "change_type"},
                                  {restart, "checkpoint"},
                                  {capture, "capture"}})
        f[path] = "void " + functions.at(path) + "(){view.immune." + op + "();}";
    auto check = [](const Files& files)
    {
        Index a(files);
        Report r;
        Lifecycle{r, a}.owner("immune", "resident_immune");
        return r;
    };
    EXPECT_TRUE(check(f).errors.empty());
    for (auto& [path, src] : f)
    {
        auto bad = f;
        bad[path] = "//" + src;
        EXPECT_TRUE(found(check(bad), path + ":1: PC402"));
        bad[path] = src + "\n" + src;
        EXPECT_TRUE(found(check(bad), path + ":2: PC402"));
    }
    f[init] = "view.immune.seed();";
    EXPECT_TRUE(found(check(f), "initialize.cpp:1: PC402"));
}
TEST(Wiring, ParameterBindingAndIngestion)
{
    string call = "view.signal=signal_binding<>::bind(program.signal,p.signal);";
    for (auto& body : Words{call, "//" + call, call + call, replace(call, "signal_binding", "wrong_binding")})
    {
        Index a(
            Files{{setup, "void prepare_columns(){static_assert(ParameterBinding<signal_binding<>>);" + body + "\n}"}});
        Report r;
        Lifecycle{r, a}.owner("signal", "resident_signal");
        EXPECT_EQ(r.errors.empty(), body == call);
    }
    call = "view.custom_data.ingest(source,target);";
    for (auto& src : Words{"void resident_absorb(){" + call + "}", "void other(){" + call + "}",
                           "void resident_absorb(){" + call + call + "}", "void resident_absorb(){}"})
    {
        Index a(Files{{contacts, src}});
        Report r;
        Lifecycle{r, a}.expect(contacts, "custom_data", "ingest");
        EXPECT_EQ(r.errors.empty(), src == "void resident_absorb(){" + call + "}");
    }
}
TEST(Wiring, PlateStages)
{
    for (string stage : {"base", "attachment", "placement"})
    {
        Files calls;
        if (stage == "placement")
            for (string fn : {"resident_load_cells", "resident_generate_cells", "seed_insertions"})
                calls[fn] = "place";
        else
            calls["seed_resident_row"] = "seed";
        if (stage != "base")
            calls["apply_measurements"] = "measure";
        string src;
        for (auto& [fn, op] : calls)
            src += "void " + fn + "(){view.feature." + op + "();}";
        auto check = [&](const string& text)
        {
            Index a(Files{{init, text}});
            Report r;
            Lifecycle{r, a}.plate("feature", "plate_initialization::" + stage);
            return r;
        };
        EXPECT_TRUE(check(src).errors.empty());
        for (auto& [fn, op] : calls)
        {
            EXPECT_TRUE(found(check(replace(src, fn, "wrong")), "feature." + op));
            EXPECT_TRUE(found(check(src + "void " + fn + "(){view.feature." + op + "();}"), "feature." + op));
        }
    }
}
TEST(Wiring, RelationshipRepair)
{
    Files f{{links, "void resident_disconnect(){view.attacks.disconnect(slot);} void "
                    "resident_relocate_edges(){view.attacks.relocate(from,to);}"},
            {restart, "void rebuild_attack_index(){graph.reconstruct(slot,count,exchange);}void "
                      "checkpoint_resident_cells(){view.attacks.clear_index(count,fill);rebuild_attack_index();}"},
            {pop + "graph.h", "struct graph_view{static constexpr bool rebuild_index=true;};"}};
    auto check = [&]()
    {
        Index a(f);
        Report r;
        Lifecycle{r, a}.relationship("attacks", a.record("graph_view"));
        return r;
    };
    EXPECT_TRUE(check().errors.empty());
    f[move_tail] = "void resident_move_tail(){view.attacks.relocate(tail,slot);}";
    EXPECT_TRUE(found(check(), "expected 0 calls to attacks.relocate"));
    f.erase(move_tail);
    f[restart] = replace(f[restart], "graph.reconstruct", "other.reconstruct");
    EXPECT_TRUE(found(check(), "rebuild_attack_index"));
}
TEST(Wiring, Removal)
{
    string src =
        R"(void resident_remove_linked(){resident_disconnect();view.spatial.remove_from_bin();resident_relocate_edges();resident_move_tail();view.spatial.relocate_bin();}
void resident_fill_vacancy(){resident_move_tail();})";
    auto check = [&](string body)
    {
        Index a(Files{{commit, "void resident_commit_population(){resident_remove_linked();}void "
                               "resident_fill_vacancies(){resident_fill_vacancy();}"},
                      {move_tail, body}});
        Report r;
        Lifecycle{r, a}.removal();
        return r;
    };
    EXPECT_TRUE(check(src).errors.empty());
    for (auto& body : Words{replace(src, "resident_relocate_edges();resident_move_tail();",
                                    "resident_move_tail();resident_relocate_edges();"),
                            replace(src, "resident_fill_vacancy(){", "resident_fill_vacancy(){resident_disconnect();"),
                            replace(src, "view.spatial.relocate_bin();", "")})
        EXPECT_TRUE(found(check(body), "PC402"));
}
TEST(Wiring, CheckpointOrder)
{
    Words rows{"execution.checkpoint",
               "cells.checkpoint",
               "kinematics.checkpoint_locations",
               "volume.checkpoint_components",
               "cycle.checkpoint",
               "kinematics.checkpoint_motion",
               "cell_damage.checkpoint",
               "volume.checkpoint_targets",
               "kinematics.checkpoint_speed",
               "volume.checkpoint_geometry",
               "secretion.checkpoint",
               "rates.checkpoint",
               "spatial.checkpoint"};
    auto check = [](const Words& order)
    {
        string src = "void checkpoint_columns(){";
        for (auto& call : order)
            src += "v." + call + "();";
        Index a(Files{{restart, src + "}"}});
        Report r;
        Lifecycle{r, a}.order(restart, "checkpoint_columns", segments);
        return r;
    };
    EXPECT_TRUE(check(rows).errors.empty());
    auto bad = rows;
    std::ranges::reverse(bad);
    EXPECT_TRUE(found(check(bad), "PC402"));
    bad = rows;
    bad.pop_back();
    EXPECT_TRUE(found(check(bad), "PC402"));
    bad = rows;
    bad.push_back(rows.back());
    EXPECT_TRUE(found(check(bad), "PC402"));
    bad = rows;
    bad.front() = "volume.checkpoint";
    EXPECT_TRUE(found(check(bad), "PC402"));
}
TEST(Wiring, Transfers)
{
    for (auto& path : {restart, capture, division})
    {
        for (string expr : {"view.rates.column(s)", "view.secretion.column(s)", "table->column(index(x,y))"})
            EXPECT_TRUE(inspect(path, "void read(){auto value=" + expr + ";}").errors.empty());
        for (string stmt : {"stream.column(view.raw);", "archive->column(rows,count);", "writer.column(view.raw,n);"})
            EXPECT_TRUE(found(inspect(path, "void save(){" + stmt + "}"), "PC402"));
    }
    auto path = pop + "output/capture/projection.h";
    string src = R"(template<class T> void download_span(std::span<T> destination,std::span<const T> source){
if(destination.size()!=source.size())throw std::length_error("mismatch");
if(!destination.empty())download_bytes(destination.data(),source.data(),destination.size_bytes());})";
    EXPECT_TRUE(inspect(path, src).errors.empty());
    for (auto& [old, next] : Files{{"source.data()", "view.raw"},
                                   {"destination.size_bytes()", "bytes"},
                                   {"!=", "=="},
                                   {"span<const T>", "span<const double>"},
                                   {"!destination.empty()", "view.enabled()"}})
        EXPECT_TRUE(found(inspect(path, replace(src, old, next)), "PC402"));
    EXPECT_TRUE(found(inspect(path, src + "void save(){download_bytes(dst,src,bytes);}"), "PC402"));
    EXPECT_TRUE(found(inspect(pop + "lifecycle/removal/wash.cpp", src), "PC402"));
}
TEST(Wiring, Lineage)
{
    auto path = pop + "lifecycle/lineage/events.h";
    for (auto& [kind, fn] : Files{{"resident_lineage", "checkpoint"}, {"lineage_event_storage", "drain"}})
    {
        string call = fn == "checkpoint" ? "stream.column(ancestry,rows);" : "download_bytes(result,events,bytes);";
        for (auto& src : Words{"class " + kind + "{void " + fn + "(){" + call + "}};",
                               "void " + kind + "::" + fn + "(){" + call + "}"})
        {
            EXPECT_TRUE(inspect(path, src).errors.empty());
            for (auto& bad :
                 Words{replace(src, kind, "scheduler"), replace(src, fn, "other"), "void " + fn + "(){" + call + "}"})
                EXPECT_TRUE(found(inspect(path, bad), "PC402"));
            Report r;
            sites(r, Index(Files{}), path, Unit(src));
            EXPECT_TRUE(found(r, "PC402"));
        }
    }
    EXPECT_TRUE(inspect(tick, "auto drain_lineage_events(){return p.lineage_events.drain();}").errors.empty());
    EXPECT_TRUE(found(inspect(tick, "void drain_lineage_events(){download_bytes(out,events,n);}"), "PC402"));
}
TEST(Wiring, ObservationPlan)
{
    string visit = "observations.visit(emit);";
    string body = "void write_cell_snapshot_column(){Snapshot_Observations observations{frame};Row_Buffer "
                  "value{output,index};Row_Sink emit{context,value};" +
                  visit + "}";
    EXPECT_TRUE(inspect(writer, body, true).errors.empty());
    for (auto& bad : Words{"", visit + visit, "other.visit(emit);", "observations.visit(other);",
                           visit + "value.legacy_array(ptr,3);", visit + "another(emit);"})
        EXPECT_TRUE(found(inspect(writer, replace(body, visit, bad), true), "PC403"));
    auto r = inspect("io/snapshot/snapshot.cpp",
                     "void save_snapshot(){\nadd(name,units,1);\nadd(name,units,1);\nadd(name,units,1);}");
    EXPECT_EQ(r.errors.size(), 3u);
}
const string schema_source = "table Model {\n enabled:bool = null;\n values:[double] (preserve_empty);\n}";
TEST(Schema, FileIdentifiersDoNotBypassSlotChecks)
{
    Report r;
    Schema original(r, {{"model.fbs", schema_source}});
    Schema tagged(r, {{"model.fbs", schema_source + R"(file_identifier "PCM2";)"}});
    tagged.compare_generation(r, tagged);
    EXPECT_TRUE(r.errors.empty());
    tagged.compare_generation(r, original);
    EXPECT_TRUE(found(r, "PC002"));
    Report changed;
    Schema renamed(changed, {{"model.fbs", replace(schema_source, "enabled", "other") + R"(file_identifier "PCM2";)"}});
    renamed.compare_generation(changed, tagged);
    renamed.compare(changed, tagged.wire);
    EXPECT_TRUE(found(changed, "PC002"));
}

TEST(ConfigurationSchema, FieldNamesAndFlattenedKeys)
{
    const string path = "src/schema/model.fbs";
    const string valid = "table Traction {\n"
                         "  initial_pn:double = null (units: \"pN\", column: \"plate_traction_pN\");\n"
                         "}\n"
                         "table Model {\n"
                         "  traction:Traction (inline_fields);\n"
                         "  ordinary2:bool = null;\n"
                         "}\n";
    Report good;
    check_config_field_names(good, Schema(good, {{path, valid}}));
    EXPECT_TRUE(good.errors.empty());

    Report wrong_case;
    auto uppercase = replace(valid, "initial_pn:", "initial_pN:");
    check_config_field_names(wrong_case, Schema(wrong_case, {{path, uppercase}}));
    EXPECT_TRUE(found(wrong_case, "model.fbs:2: PC705 Traction.initial_pN"));
    EXPECT_TRUE(found(wrong_case, "Use lowercase snake_case"));

    Report collision;
    auto duplicate = replace(valid, "ordinary2:", "initial_pn:");
    check_config_field_names(collision, Schema(collision, {{path, duplicate}}));
    EXPECT_TRUE(found(collision, "model.fbs:6: PC705 Model.initial_pn"));
    EXPECT_TRUE(found(collision, "every flattened key is unique"));
}

TEST(ConfigurationSchema, StringsHaveTextualRoles)
{
    const string path = "src/schema/model.fbs";
    const string valid = "table YamlValue {\n"
                         "  scalar:string (text_role: \"metadata\");\n"
                         "}\n"
                         "table Parameter {\n"
                         "  text:string (text_role: \"user_text\");\n"
                         "  filename:string (text_role: \"path\");\n"
                         "  time_units:string (text_role: \"units\");\n"
                         "  value:[double] (scalar_or_vector, preserve_empty);\n"
                         "  seed:uint = null;\n"
                         "}\n";
    Report good;
    check_config_numeric_types(good, Schema(good, {{path, valid}}));
    EXPECT_TRUE(good.errors.empty());

    Report wrong;
    auto string_seed = replace(valid, "seed:uint = null", "seed:string (text_role: \"metadata\")");
    check_config_numeric_types(wrong, Schema(wrong, {{path, string_seed}}));
    EXPECT_TRUE(found(wrong, "model.fbs:9: PC706 Parameter.seed"));
    EXPECT_TRUE(found(wrong, "Use an optional numeric scalar or numeric vector"));
}

TEST(ConfigurationSchema, RejectsAdministrativeWrappers)
{
    const string path = "src/schema/model.fbs";
    const string valid = "table ContactGuidance {\n strength:double = null;\n}\n"
                         "table CellTraits {\n contact_guidance:ContactGuidance;\n}\n"
                         "table Model {\n traits:CellTraits (inline_fields);\n}\n";
    Report good;
    check_config_wrappers(good, Schema(good, {{path, valid}}));
    EXPECT_TRUE(good.errors.empty());

    Report wrong;
    const string invalid = "table MotilityOptions {\n enabled:bool = null;\n}\n"
                           "table Motility {\n options:MotilityOptions;\n}\n"
                           "table Rows {\n values:[double];\n}\n"
                           "table Model {\n rows:Rows;\n}\n";
    check_config_wrappers(wrong, Schema(wrong, {{path, invalid}}));
    EXPECT_TRUE(found(wrong, "model.fbs:5: PC707 Motility.options"));
    EXPECT_TRUE(found(wrong, "Place the controls directly on Motility"));
    EXPECT_TRUE(found(wrong, "model.fbs:7: PC707 Rows"));
}

TEST(ConfigurationSchema, NamedCollectionsRequireAKeyOrSequenceRole)
{
    const string path = "src/schema/model.fbs";
    const string valid = "table NamedValue {\n name:string;\n value:double = null;\n}\n"
                         "table Model {\n attack:[NamedValue] (map_key: \"name\", map_value: \"value\");\n"
                         " regulators:[NamedValue] (sequence_role: \"ordered_program\");\n}\n";
    Report good;
    check_named_collections(good, Schema(good, {{path, valid}}));
    EXPECT_TRUE(good.errors.empty());

    Report missing;
    auto vector = replace(valid, " (map_key: \"name\", map_value: \"value\")", "");
    check_named_collections(missing, Schema(missing, {{path, vector}}));
    EXPECT_TRUE(found(missing, "model.fbs:6: PC708 Model.attack"));
    EXPECT_TRUE(found(missing, "Declare map_key or a sequence_role"));

    Report invalid;
    auto bad_key = replace(valid, "map_key: \"name\"", "map_key: \"missing\"");
    check_named_collections(invalid, Schema(invalid, {{path, bad_key}}));
    EXPECT_TRUE(found(invalid, "missing or non-string map key"));
}

TEST(ConfigurationExamples, IdentifiersAndReferencesUseSchemaRoles)
{
    const string path = "examples/test/model.yaml";
    const string descriptor = "table Cell {\n"
                              " name:string (identifier: \"cells\");\n"
                              " label:string (text_role: \"label\");\n"
                              " parent:string (reference: \"cells\");\n"
                              "}\n"
                              "table Model {\n cells:[Cell] (map_key: \"name\");\n}\n";
    Report good;
    const Schema schema(good, {{"model.fbs", descriptor}});
    ExampleConfig(good, path, schema, "cells:\n  cd8_t_cell:\n    label: CD8 T cell\n  child:\n    parent: cd8_t_cell\n").check();
    EXPECT_TRUE(good.errors.empty());

    Report wrong;
    ExampleConfig(wrong, path, schema, "cells:\n  CD8 T cell: {}\n  child: {parent: missing}\n  child: {}\n").check();
    EXPECT_TRUE(found(wrong, "model.yaml:2: PC709 Invalid model identifier"));
    EXPECT_TRUE(found(wrong, "Use lowercase snake_case"));
    EXPECT_TRUE(found(wrong, "model.yaml:3: PC709 Unknown cells identifier"));
    EXPECT_TRUE(found(wrong, "model.yaml:4: PC709 Duplicate mapping key"));
}

TEST(ConfigurationExamples, FlagsVocabularyInConfigRecords)
{
    const string path = "examples/test/model.yaml";
    const string descriptor = "table InitialPopulation {\n random_per_type:long = null;\n}\n"
                              "table YamlValue {\n scalar:string;\n}\n"
                              "table Model {\n initial:InitialPopulation;\n custom_metadata:YamlValue;\n}\n";
    Report good;
    const Schema schema(good, {{"model.fbs", descriptor}});
    ExampleConfig(good, path, schema, "initial:\n  random_per_type: 1\ncustom_metadata:\n  parent_type: phenotype\n").check();
    EXPECT_TRUE(good.errors.empty());

    Report wrong;
    ExampleConfig(wrong, path, schema, "initial_conditions: {cell_positions: {enabled: true}}\n").check();
    EXPECT_TRUE(found(wrong, "model.yaml:1: PC710 Legacy configuration property initial_conditions"));
    EXPECT_TRUE(found(wrong, "Move the value to the corresponding current model field"));
}

TEST(ConfigurationExamples, PythonAliasesAndLiteralIdentifiers)
{
    const string path = "examples/test/model.py";
    const string descriptor = "table CellLattice {\n cell_type:string (reference: \"cells\");\n}\n"
                              "table Cell {\n name:string (identifier: \"cells\");\n}\n"
                              "table Model {\n cells:[Cell] (map_key: \"name\");\n lattice:CellLattice;\n}\n";
    Report report;
    const Schema schema(report, {{"model.fbs", descriptor}});
    const string syntax = R"(
node: Module
body:
  - node: Import
    names: [{name: physicell_api, asname: api}]
  - node: Assign
    targets: [{node: Name, id: cell}]
    value: {node: Constant, literal_kind: str, value: 'CD8 T cell', line: 2}
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: CellLattice}
    keywords:
      - {arg: cell_type, value: {node: Name, id: cell}, line: 3}
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: Model}
    keywords:
      - {arg: user_parameters, value: {node: Dict, keys: [], values: []}, line: 4}
      - arg: cells
        value:
          node: Dict
          keys: [{node: Constant, literal_kind: str, value: founder, line: 5}]
          values: [{node: Dict, keys: [], values: []}]
      - arg: lattice
        value:
          node: Dict
          keys: [{node: Constant, literal_kind: str, value: cell_type, line: 6}]
          values: [{node: Constant, literal_kind: str, value: missing, line: 6}]
)";
    PythonConfig(report, path, schema, syntax).check();
    EXPECT_TRUE(found(report, "model.py:2: PC709 Invalid model identifier"));
    EXPECT_TRUE(found(report, "model.py:4: PC710 Legacy configuration property user_parameters"));
    EXPECT_TRUE(found(report, "model.py:6: PC709 Unknown cells identifier"));
}

TEST(Schema, WireSlots)
{
    Report r;
    Schema initial(r, {{"model.fbs", schema_source}});
    auto check = [&](string src)
    {
        Report result;
        Schema current(result, {{"model.fbs", src}});
        current.compare(result, initial.wire);
        return result;
    };
    EXPECT_TRUE(check(replace(schema_source, "}", "new_field:string;}")).errors.empty());
    for (auto& bad : Words{"table Model { values:[double] (preserve_empty); enabled:bool = null; }",
                           replace(schema_source, "bool", "uint"), replace(schema_source, "enabled", "renamed"),
                           replace(schema_source, " (preserve_empty)", ""),
                           replace(schema_source, "values:[double] (preserve_empty);", ""),
                           replace(schema_source, "}", "late:string (required);}"),
                           replace(schema_source, "}", "late:string (mandatory);}"),
                           replace(schema_source, "Model", "Renamed"), replace(schema_source, " = null", "")})
        EXPECT_TRUE(found(check(bad), "PC002")) << bad;
}
TEST(Schema, GeneratedAdapters)
{
    string header = R"(struct Model::Traits { static constexpr auto field_names = {"enabled","values"}; };)";
    string visitor = R"(void visit(ModelT& object,Reader& read){
constexpr auto& keys = Model::Traits::field_names;
read(keys[0],object.enabled);
object.values_present = read(keys[1],object.values);
})";
    auto check = [&](string h, string v)
    {
        Report r;
        Schema schema(r, {{"model.fbs", schema_source}});
        schema.adapters(r, {{"header.h", h}, {"yaml.h", v}});
        return r;
    };
    EXPECT_TRUE(check(header, visitor).errors.empty());
    EXPECT_TRUE(found(check(replace(header, "enabled", "old"), visitor), "PC002"));
    for (auto& bad : Words{replace(visitor, "read(keys[0],object.enabled);", ""),
                           replace(visitor, "object.values_present = ", ""), replace(visitor, "keys[1]", "keys[0]")})
        EXPECT_TRUE(found(check(header, bad), "PC002"));
}
TEST(Schema, ProjectedAdapters)
{
    string source = R"(table Model { rates:[Rate] (map_key: "target", map_value: "amount", preserve_empty); }
                       table Rate { target:string; amount:double = null; })";
    string header = R"(struct Model::Traits { static constexpr auto field_names = {"rates"}; };
                       struct Rate::Traits { static constexpr auto field_names = {"target","amount"}; };)";
    string visitor = R"(void visit(ModelT& object,Reader& read){
        constexpr auto& keys = Model::Traits::field_names;
        object.rates_present = read.entries(keys[0],object.rates,"target",&RateT::target,false,true,&RateT::amount);
    }
    void visit(RateT& object,Reader& read){
        constexpr auto& keys = Rate::Traits::field_names;
        read(keys[0],object.target);
        read(keys[1],object.amount);
    })";
    auto check = [&](string v) {
        Report r;
        Schema schema(r, {{"model.fbs", source}});
        schema.adapters(r, {{"header.h", header}, {"yaml.h", v}});
        return r;
    };
    EXPECT_TRUE(check(visitor).errors.empty());
    EXPECT_TRUE(found(check(replace(visitor, "&RateT::amount", "&RateT::target")), "PC002"));
}
TEST(Schema, HistoryRequiresResolvedBase)
{
    Report r;
    auto floor = inventory(r, "Model enabled:bool", "");
    EXPECT_THROW(previous_schemas("missing", [](const Words&) { return string{}; }), std::runtime_error);
    EXPECT_THROW(previous_schemas("unrelated", [](const Words& args) {
        return args.front() == "rev-parse" ? "abc"s : ""s;
    }), std::runtime_error);
    EXPECT_EQ(floor.at("Model"), Words{"enabled:bool"});
    EXPECT_TRUE(r.errors.empty());
    auto files = previous_schemas("origin/topic",
                                  [](const Words& args)
                                  {
                                      return Files{{"rev-parse", "abc"},
                                                   {"merge-base", "abc"},
                                                   {"ls-tree", "src/schema/model.fbs"},
                                                   {"show", schema_source}}
                                          .at(args[0]);
                                  });
    EXPECT_EQ(files.files.at("src/schema/model.fbs"), schema_source);
    EXPECT_FALSE(files.inventory);
    inventory(r, "Model extra:string", "Model");
    EXPECT_TRUE(found(r, "wire-baseline-v2.txt:1: PC002"));
}

Report compact_example(const string& source)
{
    Report report;
    const Schema schema(report, {{"cells.fbs", R"(
        table CellTraits {
            volume:Volume (profile_block);
            death:[Death] (profile_block);
            motility:Motility (profile_block);
        }
        table Volume { total:double = null; }
        table Death { model:string; }
        table Motility { speed:double = null; }
    )"}});
    const string path = "examples/test/model.yaml";
    AuthoredYaml yaml(report, path, source);
    CompactConfig(report, path, schema, authored_tree(yaml)).check();
    return report;
}

TEST(ConfigurationExamples, SparseRelationshipsFollowProfilesAndExplicitParents)
{
    const auto dense = compact_example(R"(cells:
  tumor:
    interactions:
      attack: {tumor: 1, helper: 0, effector: 0, other: 0}
    mechanics: {affinities: {tumor: 1, helper: 1, effector: 1, other: 1}}
  helper: {}
  effector: {}
  other: {}
)");
    EXPECT_TRUE(found(dense, "model.yaml:4: PC712 cells.tumor.interactions.attack"));
    EXPECT_TRUE(found(dense, "model.yaml:5: PC712 cells.tumor.mechanics.affinities"));
    EXPECT_TRUE(found(dense, "including zeros that clear inherited values"));

    const auto repeated = compact_example(R"(cells:
  first: {interactions: {fusion: {first: 0, second: 0}}}
  second: {interactions: {fusion: {first: 0, second: 0}}}
)");
    EXPECT_TRUE(found(repeated, "model.yaml:2: PC712"));
    EXPECT_TRUE(found(repeated, "model.yaml:3: PC712"));

    EXPECT_TRUE(compact_example(R"(cell_profiles:
  active: {interactions: {attack: {a: 1, b: 2, c: 3, d: 4}}}
cells:
  a: {profile: active}
  b: {parent: a, interactions: {attack: {a: 0, b: 0, c: 0, d: 0}}}
  c: {parent: a, interactions: {attack: {}}}
  d: {interactions: {attack: {a: 9}}}
)").errors.empty());
}

TEST(ConfigurationExamples, InactiveInputsKeepInheritedAndDormantEffects)
{
    const auto redundant = compact_example(R"(substrates:
  oxygen:
    boundary: {enabled: true, value: 38}
    faces: {xmin: {enabled: true}, xmax: {enabled: true}, ymin: {enabled: true}}
  cue: {}
cells:
  a:
    id: 0
    cycle: {asymmetric_division: {enabled: false, probabilities: {a: 1, b: 0, c: 0}}}
    motility: {advanced_chemotaxis: {enabled: false, sensitivities: {oxygen: 0, cue: 0}}}
    mechanics: {relative_equilibrium: {enabled: false}, absolute_equilibrium: {enabled: false}}
  b:
    id: 1
    mechanics: {relative_equilibrium: {enabled: false}, absolute_equilibrium: {enabled: false}}
  c: {id: 2}
)");
    EXPECT_TRUE(found(redundant, "model.yaml:4: PC713 3 face overrides"));
    EXPECT_TRUE(found(redundant, "model.yaml:8: PC713 All cell IDs"));
    EXPECT_TRUE(found(redundant, "model.yaml:9: PC713 A disabled asymmetric"));
    EXPECT_TRUE(found(redundant, "model.yaml:10: PC713 A disabled advanced chemotaxis"));
    EXPECT_TRUE(found(redundant, "model.yaml:11: PC713 Cells repeat disabled"));
    EXPECT_TRUE(found(redundant, "only the face-specific differences"));

    EXPECT_TRUE(compact_example(R"(domain: {thickness: 20}
overall: {dt_diffusion: 0.01, dt_mechanics: 0.1, dt_phenotype: 6}
substrates:
  oxygen:
    boundary: {enabled: true, value: 38}
    faces: {zmin: {enabled: true, value: 20}, zmax: {enabled: true, value: 20}}
  cue: {}
cells:
  a:
    id: 9
    cycle: {asymmetric_division: {enabled: true, probabilities: {a: 1}}}
    motility: {advanced_chemotaxis: {enabled: true, sensitivities: {oxygen: 1}}}
  b:
    parent: a
    id: 1
    cycle: {asymmetric_division: {enabled: false, probabilities: {a: 0, b: 1, c: 0}}}
    motility: {advanced_chemotaxis: {enabled: false, sensitivities: {oxygen: 0, cue: 0}}}
  c:
    id: 2
    motility: {advanced_chemotaxis: {enabled: false, sensitivities: {oxygen: 0, cue: -1}}}
)").errors.empty());
}

TEST(ConfigurationExamples, DisabledBoundariesPreserveFaceOverrides)
{
    const auto redundant = compact_example(R"(substrates:
  cue:
    boundary: {enabled: false}
    faces: {xmin: {enabled: false}}
)");
    EXPECT_TRUE(found(redundant, "PC713 A face override repeats the disabled general boundary"));
    EXPECT_TRUE(found(redundant, "PC713 The disabled general boundary supplies no active face settings"));

    EXPECT_TRUE(compact_example(R"(substrates:
  cue:
    boundary: {value: 9}
    faces: {xmin: {enabled: true}}
  oxygen:
    boundary: {enabled: true, value: 38}
    faces: {xmin: {enabled: false}}
)").errors.empty());
}

TEST(ConfigurationExamples, RequiresAnExactLatticeWithTheSameRowsAndOrder)
{
    const string header = "domain: {spacing: 20, z: [-100, 100]}\ncells: {a: {}, b: {}}\n";
    const auto population = [&](int nx, int ny, int nz, const string& prefix, bool grouped, auto edit) {
        string source = header + prefix;
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                    source += edit(x, y, z, grouped && y + ny * z >= ny * nz / 2 ? "b" : "a");
        return compact_example(source);
    };
    const auto row = [](int x, int y, int z, const string& type) {
        return "      - {cell_type: " + type + ", position_um: [" + std::to_string(x) + ", " +
               std::to_string(y) + ", " + std::to_string(z) + "]}\n";
    };
    const string initial = "initial:\n  cells:\n";
    const auto regular = population(20, 20, 1, initial, false, row);
    EXPECT_TRUE(found(regular, "model.yaml:5: PC714 initial contains 400 positions"));
    EXPECT_TRUE(found(regular, "Use initial.lattice with counts, origin_um, spacing_um and cell_type"));
    EXPECT_TRUE(found(population(10, 10, 3, "insertions:\n  - time: 3\n    cells:\n", true, row),
                      "300 positions exactly reproduced by a 10 x 10 x 3 lattice"));
    EXPECT_TRUE(population(10, 10, 1, initial, false, row).errors.empty());
    EXPECT_TRUE(population(20, 20, 1, initial, false, [&](int x, int y, int z, auto type) {
        auto text = row(x, y, z, type);
        return x == 4 && y == 3 ? replace(text, "]}", "], volume_um3: 2}") : text;
    }).errors.empty());
    EXPECT_TRUE(population(20, 20, 1, initial, false, [&](int x, int y, int z, auto type) {
        return row(x + (x == 4 && y == 3 ? 100 : 0), y, z, type);
    }).errors.empty());
    EXPECT_TRUE(population(20, 20, 1, initial, false, [&](int x, int y, int z, auto type) {
        return row(19 - x, y, z, type);
    }).errors.empty());
    EXPECT_TRUE(population(25, 40, 1, initial, false, [&](int x, int y, int z, auto type) {
        const auto angle = 2 * std::numbers::pi * y / 40;
        return "      - {cell_type: " + string(type) + ", position_um: [" +
               std::to_string(x * std::cos(angle)) + ", " + std::to_string(x * std::sin(angle)) + ", " +
               std::to_string(z) + "]}\n";
    }).errors.empty());
    EXPECT_TRUE(compact_example(header + "initial: {lattice: {counts: [20, 20, 1], cell_type: a}}\n").errors.empty());
}

TEST(ConfigurationExamples, TypedRulesPreserveCsvAliasSemantics)
{
    const string cells = "cells: {tumor: {}, effector: {}}\nsubstrates: {oxygen: {}}\n";
    const auto inline_csv = compact_example(cells + R"(rules:
  - csv_data: |
      tumor,oxygen,decreases,necrosis,3,5,4,0
      effector,contact with tumor,increases,attack tumor,1,0.25,2,0
)");
    EXPECT_TRUE(found(inline_csv, "model.yaml:4: PC715"));
    EXPECT_TRUE(found(inline_csv, "Use rules[].rows with cell, signal, response"));
    EXPECT_TRUE(compact_example(cells + R"(rules:
  - rows:
      - {cell: tumor, signal: {substrate: oxygen}, response: decreases, behavior: necrosis, limit: 3, half_max: 5, hill: 4}
      - {cell: tumor, signal: pressure, response: increases, behavior: cycle_entry, limit: 1, half_max: 5, hill: 4}
      - {cell: effector, signal: pressure, response: increases, behavior: {attack: tumor}, limit: 1, half_max: 5, hill: 4}
  - filename: historical-rules.csv
)").errors.empty());
    EXPECT_TRUE(compact_example(cells + R"(rules:
  - csv_data: |
      tumor,oxygen,promotes,necrosis,3,5,4,0
)").errors.empty());
}

TEST(ConfigurationExamples, ProfilesCompareWholeBlocksAndKeepSequenceOrder)
{
    const string volume = "volume: {total: 2000, nuclear: 500, fluid_fraction: 0.75, first: 1, second: 2, third: 3, fourth: 4, fifth: 5}";
    const string death = "death: [{model: apoptosis, first: 1, second: 2, third: 3}, {model: necrosis, first: 3, second: 2, third: 1}]";
    const auto cell = [&](const string& name, const string& timing) {
        return "  " + name + ":\n    " + volume + "\n    " + timing + "\n";
    };
    const auto duplicate = compact_example("cells:\n" + cell("a", death) + cell("b", death) + cell("c", death));
    EXPECT_TRUE(found(duplicate, "model.yaml:3: PC716"));
    EXPECT_TRUE(found(duplicate, "Extract the identical blocks into cell_profiles"));
    EXPECT_TRUE(compact_example("cells:\n" + cell("a", death) + cell("b", death) +
                                cell("c", replace(death, "third: 1", "third: 9"))).errors.empty());
    EXPECT_TRUE(compact_example("cells:\n  a: &small {volume: {total: 1}, death: [{model: apoptosis}]}\n"
                                "  b: *small\n  c: *small\n").errors.empty());
    EXPECT_TRUE(compact_example("cell_profiles:\n  shared:\n    " + volume + "\n    " + death +
                                "\ncells: {a: {profile: shared}, b: {profile: shared}, c: {profile: shared}}\n").errors.empty());
    const auto sibling = [&](const string& name) {
        return cell(name, death) + "    motility: {speed: 1}\n";
    };
    EXPECT_TRUE(found(compact_example("cells:\n" + sibling("a") + sibling("b")),
                      "PC716 Two sibling cells repeat at least three complete trait blocks"));
}

TEST(ConfigurationExamples, PreservesStoredChemotaxisAndSecretionTargets)
{
    const auto report = compact_example(R"(substrates: {oxygen: {}, cue: {}}
cells:
  a:
    motility: {chemotaxis: {enabled: false}}
    secretion: {oxygen: {target: 1}}
  b:
    parent: a
    motility: {chemotaxis: {enabled: false, substrate: cue}}
    secretion: {oxygen: {target: 1}}
  c:
    parent: a
    secretion: {oxygen: {target: 0}}
  d:
    motility: {chemotaxis: {substrate: cue}}
  e:
    parent: d
    motility: {chemotaxis: {enabled: false}}
)");
    EXPECT_EQ(report.errors.size(), 2);
    EXPECT_TRUE(found(report, "model.yaml:4: PC713 A disabled simple chemotaxis block"));
    EXPECT_TRUE(found(report, "model.yaml:9: PC713 A target-only secretion entry"));
}

TEST(ConfigurationExamples, PythonAuthoringUsesPublicConstructorsAndNamedMappings)
{
    Report report;
    const Schema schema(report, {{"model.fbs", R"(
        table Cell { name:string; motility:Motility; }
        table Motility { speed:double = null; }
        table NamedValue { name:string; value:double = null; }
        table CellProfile { name:string; }
        table Model {
            cells:[Cell] (map_key: "name");
            cell_profiles:[CellProfile] (map_key: "name");
        }
    )"}});
    const string syntax = R"(
node: Module
body:
  - node: Import
    names: [{name: physicell_api, asname: api}]
  - node: ImportFrom
    module: physicell
    names: [{name: Model}]
  - node: ImportFrom
    module: physicell_api.Model
    names: [{name: ModelT}]
    line: 3
  - node: ImportFrom
    module: examples.other.model
    names: [{name: build_model}]
    line: 4
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: Cell}
    keywords:
      - {arg: cellType, line: 5}
      - {arg: motility, value: {node: Dict, keys: [], values: [], line: 8}}
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: NamedValue}
    line: 6
  - node: Call
    func: {node: Attribute, value: {node: Name, id: Model}, attr: from_yaml}
    line: 7
)";
    PythonConfig(report, "examples/test/model.py", schema, syntax).check();
    EXPECT_TRUE(found(report, "model.py:3: PC711 Low-level"));
    EXPECT_TRUE(found(report, "model.py:4: PC711 The model imports construction code"));
    EXPECT_TRUE(found(report, "model.py:5: PC711 Generated constructor keyword cellType"));
    EXPECT_TRUE(found(report, "model.py:6: PC711 Manual named entry record"));
    EXPECT_TRUE(found(report, "model.py:7: PC711 The model loads configuration"));
    EXPECT_TRUE(found(report, "Use an ordered mapping"));
    EXPECT_TRUE(found(report, "model.py:8: PC711 Structured Motility"));
    EXPECT_TRUE(found(report, "Use api.Motility(...)"));

    Report passing;
    PythonConfig(passing, "examples/test/model.py", schema, R"(
node: Module
body:
  - node: Import
    names: [{name: physicell_api, asname: api}]
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: CellProfile}
    keywords: [{arg: name, value: {node: Constant, literal_kind: str, value: immune}}]
)").check();
    EXPECT_TRUE(passing.errors.empty());
}

TEST(ConfigurationExamples, ScalarAndCoordinateStyleFollowsSchemaTypes)
{
    Report report;
    const Schema schema(report, {{"model.fbs", R"(
        table Model { domain:Domain; options:Options; initial:Initial; }
        table Domain { x:[double] (length: 2); }
        table Options { enabled:bool = null; seed:uint = null (authoring_default: "0"); label:string; }
        table Initial { cells:[Position]; }
        table Position { position_um:[double] (coordinates: 3); }
    )"}});
    ExampleConfig(report, "examples/test/model.yaml", schema, R"(domain:
  x:
    - '-100'
    - 100
options:
  enabled: "false"
  seed: 0
  label: "123"
initial:
  cells:
    - position_um: [1,
                    0, 2]
)").check();
    EXPECT_TRUE(found(report, "PC713 Domain.x requires an inline numeric vector"));
    EXPECT_TRUE(found(report, "model.yaml:3: PC713 Domain.x uses text"));
    EXPECT_TRUE(found(report, "PC713 Options.enabled uses text"));
    EXPECT_TRUE(found(report, "PC713 Options.seed repeats its declared default"));
    EXPECT_TRUE(found(report, "PC713 Position.position_um requires an inline numeric vector"));
    EXPECT_EQ(report.errors.size(), 5);

    Report passing;
    ExampleConfig(passing, "examples/test/model.yaml", schema, R"(domain:
  x: [-100, 100]
options:
  enabled: false
  label: "123"
initial:
  cells:
    - position_um: [1, 0, 2]
)").check();
    EXPECT_TRUE(passing.errors.empty());

    Report python;
    PythonConfig(python, "examples/test/model.py", schema, R"(
node: Module
body:
  - node: Import
    names: [{name: physicell_api, asname: api}]
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: Options}
    keywords:
      - {arg: enabled, value: {node: Constant, literal_kind: str, value: "false", line: 5}}
      - {arg: seed, value: {node: Constant, literal_kind: int, value: 0, line: 6}}
      - {arg: label, value: {node: Constant, literal_kind: str, value: "123", line: 7}}
  - node: Call
    func: {node: Attribute, value: {node: Name, id: api}, attr: Domain}
    keywords:
      - arg: x
        value:
          node: List
          line: 9
          end_line: 12
          elts:
            - {node: Constant, literal_kind: str, value: "-100", line: 10}
            - {node: Constant, literal_kind: int, value: 100, line: 11}
)").check();
    EXPECT_TRUE(found(python, "model.py:5: PC713 Options.enabled uses text"));
    EXPECT_TRUE(found(python, "model.py:6: PC713 Options.seed repeats its declared default"));
    EXPECT_TRUE(found(python, "model.py:9: PC713 Domain.x spans multiple lines"));
    EXPECT_TRUE(found(python, "model.py:10: PC713 Domain.x uses text"));
    EXPECT_EQ(python.errors.size(), 4);
}

TEST(ConfigurationExamples, RequiresBlockCollectionsExceptVectorsAndExplicitEmptyValues)
{
    Report report;
    const Schema schema(report, {{"model.fbs", R"(
        table Model { options:Options; metadata:YamlValue; labels:[string]; samples:[double]; }
        table Options { seed:uint = null; }
        table YamlValue { scalar:string; }
    )"}});
    const string source = R"(options: {seed: 17}
metadata:
  nested:
    - {detail: value}
labels: [first, second]
samples: [1, 2]
)";
    ExampleConfig(report, "examples/test/model.yaml", schema, source).check();
    EXPECT_TRUE(found(report, "model.yaml:1: PC713 Use block YAML for mappings"));
    EXPECT_TRUE(found(report, "model.yaml:4: PC713 Use block YAML for mappings"));
    EXPECT_TRUE(found(report, "model.yaml:5: PC713 Use block YAML for non-vector sequences"));
    EXPECT_TRUE(found(report, "model.yaml:6: PC713 Use block YAML for non-vector sequences"));
    EXPECT_EQ(report.errors.size(), 4);

    Report fixture;
    ExampleConfig(fixture, "tests/fixtures/schema/test.yaml", schema, source).check();
    EXPECT_TRUE(fixture.errors.empty());

    Report passing;
    ExampleConfig(passing, "examples/test/model.yaml", schema, R"(options:
  seed: 17
metadata: {}
labels: []
samples:
  - 1
  - 2
)").check();
    EXPECT_TRUE(passing.errors.empty());
}

TEST(ConfigurationExamples, EngineDefaultsKeepInheritedOverrides)
{
    const auto redundant = compact_example(R"(substrates: {oxygen: {}}
cells:
  a:
    mechanics: {attachment_rate: 0, affinities: {a: 1}}
    secretion: {oxygen: {rate: 0, export_rate: 0}}
)");
    EXPECT_TRUE(found(redundant, "PC712 cells.a.mechanics.affinities.a repeats its incoming affinity"));
    EXPECT_TRUE(found(redundant, "PC713 cells.a.mechanics.attachment_rate repeats its cell default"));
    EXPECT_TRUE(found(redundant, "PC713 cells.a.secretion.oxygen.rate repeats its cell default"));
    EXPECT_TRUE(found(redundant, "PC713 cells.a.secretion.oxygen.export_rate repeats its cell default"));
    EXPECT_TRUE(compact_example(R"(substrates: {oxygen: {}}
cells:
  a:
    mechanics: {attachment_rate: 2, affinities: {a: 2}}
    secretion: {oxygen: {rate: 3, export_rate: 4}}
  b:
    parent: a
    mechanics: {attachment_rate: 0, affinities: {a: 1}}
    secretion: {oxygen: {rate: 0, export_rate: 0}}
)").errors.empty());
}
} // namespace
