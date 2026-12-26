# Host, device, and Python verification.
TEST_RULES := make/tests.mk

CLANG_TIDY ?= clang-tidy
PYTEST = $(PYTHON) -m pytest -q
PEERS ?= 2

.PHONY: check check-molecular check-analysis check-models check-gpu check-gpu-memcheck check-multi-gpu check-gpu-parity check-precision check-precision-gpu tidy-unused

HOST := $(BUILD)/tests/cpp/components/components_host.o
REGULATION_TEST := primitives/regulation/test_regulation
# Record tests outside CHECKS where their build or run target uses them.
SPECIAL_TESTS :=
register_test = $(eval SPECIAL_TESTS += $(1))$(1)
CHECKS := test_architecture test_flatbuffers test_lattice test_diffusion test_diffusion_integration test_positions test_matlab test_population_limits test_snapshot_ids test_checkpoint_archive test_metabolism test_molecular_checkpoint $(REGULATION_TEST)
KOKKOS_CHECKS := test_diffusion test_diffusion_integration test_positions
GTEST_SRC ?= build/googletest-src
GTEST_SOURCE := $(GTEST_SRC)/googletest
GTEST_HEADER := $(GTEST_SOURCE)/include/gtest/gtest.h
GTEST_FLAGS := -isystem $(GTEST_SOURCE)/include
GTEST_OBJECTS := $(addprefix $(BUILD)/googletest/,gtest-all.o gtest_main.o)
NATIVE_TEST_OBJECTS := $(addprefix $(BUILD)/tests/cpp/,$(addsuffix .o,$(CHECKS)))
TEST_OBJECTS := $(addprefix $(BUILD)/tests/cpp/,$(addsuffix .o,$(CHECKS) test_repeated_runs test_precision schema_reader))

$(HOST): tests/cpp/components/components.cpp $(ENGINE_RULES) $(TEST_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) -MMD -MP -c $< -o $@

ifeq ($(origin GTEST_SRC),file)
$(GTEST_HEADER):
	@mkdir -p $(dir $(GTEST_SRC))
	@set -e; tmp=$$(mktemp -d "$(GTEST_SRC).XXXXXXXX"); \
	trap 'rm -rf "$$tmp"' EXIT; \
	git clone --depth 1 --branch v1.17.0 https://github.com/google/googletest.git "$$tmp"; \
	test "$$(git -C "$$tmp" rev-parse HEAD)" = 52eb8108c5bdec04579160ae17225d66034bd723; \
	mv "$$tmp" "$(GTEST_SRC)"
endif

$(GTEST_OBJECTS): $(BUILD)/googletest/%.o: $(GTEST_HEADER) $(ENGINE_RULES) $(TEST_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(GTEST_FLAGS) -I$(GTEST_SOURCE) $(CXXFLAGS) -pthread -MMD -MP -c $(GTEST_SOURCE)/src/$*.cc -o $@

$(NATIVE_TEST_OBJECTS): $(BUILD)/tests/cpp/%.o: tests/cpp/%.cpp $(ENGINE_RULES) $(TEST_RULES) $(HOST_STAMP) $(GTEST_HEADER)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(FLATBUFFERS_FLAGS) $(GTEST_FLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) $(HOST_WARNINGS) -pthread -MMD -MP -c $< -o $@

$(addprefix $(BUILD)/,$(CHECKS)) $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS))): $(GTEST_OBJECTS)
$(addprefix $(BUILD)/,$(CHECKS)): LDLIBS += -pthread

$(BUILD)/test_diffusion_integration $(BUILD)/test_diffusion_integration_gpu: $(BUILD)/$(CORE)/simulation/numerics/vector_math.o
$(BUILD)/tests/cpp/schema_reader.o: tests/cpp/schema_reader.cpp $(ENGINE_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(FLATBUFFERS_FLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) $(HOST_WARNINGS) -MMD -MP -c $< -o $@

$(BUILD)/schema_reader: $(BUILD)/tests/cpp/schema_reader.o \
    $(BUILD)/$(CORE)/io/input/model_config.o $(BUILD)/$(CORE)/io/input/yaml_config.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -o $@

$(BUILD)/test_lattice: $(BUILD)/tests/cpp/test_lattice.o \
    $(BUILD)/$(CORE)/simulation/population/input/lattice.o $(BUILD)/$(CORE)/io/input/yaml_config.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -o $@

$(BUILD)/test_flatbuffers: $(BUILD)/tests/cpp/test_flatbuffers.o \
    $(BUILD)/$(CORE)/io/input/model_config.o $(BUILD)/$(CORE)/io/input/yaml_config.o \
    $(BUILD)/$(CORE)/simulation/run/input/output_schedule.o \
    $(BUILD)/$(CORE)/simulation/cell/input/expression/translation.o \
    $(BUILD)/$(CORE)/simulation/intracellular/input/values.o \
    $(BUILD)/$(CORE)/simulation/intracellular/input/regulation.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -o $@

$(BUILD)/test_checkpoint_archive: $(BUILD)/tests/cpp/test_checkpoint_archive.o $(BUILD)/$(CORE)/io/checkpoint/archive.o $(BUILD)/$(CORE)/io/input/yaml_config.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -o $@

$(BUILD)/test_matlab: $(BUILD)/$(CORE)/simulation/field/host/matlab.o
$(BUILD)/test_snapshot_ids: $(BUILD)/tests/cpp/test_snapshot_ids.o $(BUILD)/$(CORE)/io/snapshot/snapshot_ids.o \
    $(BUILD)/$(CORE)/io/snapshot/snapshot_graphs.o $(BUILD)/$(CORE)/simulation/cell/model/phenotype.o \
    $(BUILD)/$(CORE)/simulation/cell/model/cycle.o $(BUILD)/$(CORE)/simulation/cell/model/constants.o \
    $(BUILD)/$(CORE)/simulation/population/setup/initial_snapshot.o $(BUILD)/$(CORE)/simulation/population/setup/sheet_observations.o \
    $(BUILD)/$(CORE)/io/snapshot/snapshot_projection.o $(BUILD)/$(CORE)/simulation/cell/model/custom.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) -o $@

$(BUILD)/%: $(BUILD)/tests/cpp/%.o $(HOST) $(HOST_LINK_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) -o $@

$(BUILD)/%_gpu: $(BUILD)/tests/cpp/%.o $(KOKKOS_COMPONENTS) $(KOKKOS_FIELD) $(BUILD)/$(CORE)/simulation/field/host/liquid_delivery.o $(GPU_RUNTIME) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) -o $@

AUDIT := $(BUILD)/architecture
AUDIT_HEADERS := $(wildcard tools/architecture/*.h)
$(AUDIT): tools/architecture/check.cpp $(AUDIT_HEADERS) $(HOST_STAMP) $(TEST_RULES)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(YAML_CFLAGS) $(CXXFLAGS) $(HOST_WARNINGS) $< $(LDFLAGS) $(YAML_LIBS) -o $@

$(BUILD)/test_architecture: $(BUILD)/tests/cpp/test_architecture.o $(BUILD)/tests/cpp/$(call register_test,test_contracts).o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -o $@

$(BUILD)/tests/cpp/test_architecture.o: CPPFLAGS += -I. $(YAML_CFLAGS)
$(BUILD)/tests/cpp/test_contracts.o: tests/cpp/test_contracts.cpp $(HOST_STAMP) $(TEST_RULES)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) $(HOST_WARNINGS) -MMD -MP -c $< -o $@

-include $(BUILD)/tests/cpp/test_contracts.d

check: $(BUILD)/schema_reader $(addprefix $(BUILD)/,$(CHECKS))
	@set -e; for test in $(addprefix $(BUILD)/,$(CHECKS)); do "$$test" --gtest_fail_if_no_test_linked; done

check-molecular: $(BUILD)/test_molecular_checkpoint $(BUILD)/$(REGULATION_TEST)
	@set -e; for test in $^; do "$$test" --gtest_fail_if_no_test_linked; done

.PHONY: lint check-includes check-boundaries check-architecture check-native-contracts check-native-with-bindings
.PHONY: check-schema check-config-schema check-config-examples
check-config-schema: $(AUDIT)
	$(AUDIT) config-schema

check-config-examples: $(AUDIT)
	$(AUDIT) config-examples "$(PYTHON)"

check-schema: $(AUDIT) check-config-schema
	$(AUDIT) schema
	$(MAKE) $(BUILD)/schema_reader
	PHYSICELL_SCHEMA_READER="$(abspath $(BUILD)/schema_reader)" $(PYTEST) tests/python/api/test_schema_contract.py tests/python/api/test_composition.py tests/python/api/test_authoring.py
	@if [ -n "$(FLATC)" ] || [ -x "$(LOCAL_FLATC)" ] || command -v flatc >/dev/null; then \
	    $(PYTHON) tools/codegen/generate_flatbuffers.py --check; \
	else echo "Skipping FlatBuffers check (flatc unavailable)"; fi

.PHONY: check-links check-state
check-links: $(AUDIT)
	git ls-files -z --cached --others --exclude-standard | $(AUDIT) links

check-state: $(AUDIT)
	$(AUDIT) state

lint: check-architecture check-links
	$(PYTHON) -m ruff check src/python tools tests examples

check-includes: $(AUDIT)
	@$(AUDIT) repository $(addsuffix .cpp,$(CHECKS) $(SPECIAL_TESTS))
	@$(AUDIT) includes $(BACKEND) \
		--host $(patsubst $(BUILD)/%.o,%.cpp,$(MAIN) $(APP) $(FIELD)) $(CORE)/python_module.cpp \
		--device $(patsubst $(BUILD)/%.o,%.cpp,$(KOKKOS_ENGINE))

check-architecture: check-includes check-state check-schema check-config-examples
	$(PYTHON) -m tools.validation.check_python_api
	$(PYTEST) -q --collect-only --native-contracts -m 'native and not gpu' $(CONTRACT_SUITES)

CONTRACT_SUITES := tests/python

check-boundaries: check-architecture $(BUILD)/test_architecture
	$(BUILD)/test_architecture --gtest_fail_if_no_test_linked
	@set -e; for header in $$(find $(CORE)/simulation/primitives $(CORE)/simulation/contracts -name '*.h'); do \
		for fp32 in 0 1; do printf '#include "%s"\n' "$$header" | \
			$(CXX) $(CPPFLAGS) -std=c++20 -I$(CORE) -DPHYSICELL_FP32=$$fp32 -x c++ -fsyntax-only -; done; done
	PYTHONPATH="src/python:tests/python$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTEST) tests/python/tools/test*boundaries.py

check-analysis:
	$(PYTEST) tests/python/api/test_snapshot.py tests/python/tools/test_lattice.py tests/python/tools/test_converter.py

check-models: project_gpu
	SLOT_BITS=$(SLOT_BITS) $(PYTEST) --require-native -m native_yaml tests/python/integration

$(BUILD)/test_repeated_runs_gpu: $(BUILD)/tests/cpp/test_repeated_runs.o $(APP) $(FIELD) $(KOKKOS_ENGINE) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) $(YAML_LIBS) -o $@

.PHONY: check-kokkos
check-kokkos: project_gpu $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS)))
	@set -e; for test in $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS))); do "$$test" --gtest_fail_if_no_test_linked; done

check-native-contracts: check-schema
check-native-contracts: binding_target := check-native-with-bindings
check-gpu: binding_target := check-gpu-with-bindings
check-gpu check-native-contracts:
	$(MAKE) $(binding_target) BUILD="$(BUILD)/gpu-tests" CXXFLAGS="$(CXXFLAGS) -fPIC" \
		NVCC_FLAGS="$(NVCC_FLAGS) -Xcompiler=-fPIC" \
		SYCL_FLAGS="$(SYCL_FLAGS) -fPIC" \
		PYTHON_CFLAGS="$(PYTHON_LIMITED_FLAGS)"

check-native-with-bindings: project_gpu python-extension check-resident
	SLOT_BITS=$(SLOT_BITS) PHYSICELL_TEST_EXTENSION="$(abspath $(BUILD)/_native.so)" \
		$(PYTEST) --require-native --native-contracts -m 'native and not gpu' $(CONTRACT_SUITES)
	SLOT_BITS=$(SLOT_BITS) $(PYTEST) --require-native -m 'native_yaml and not native' tests/python/integration

.PHONY: check-gpu-with-bindings
check-gpu-with-bindings: check-kokkos $(BUILD)/$(call register_test,test_repeated_runs)_gpu python-extension
	./project_gpu
	PHYSICELL_TEST_EXTENSION="$(abspath $(BUILD)/_native.so)" \
		$(PYTEST) --require-native --require-gpu --build-dir $(BUILD) tests/python/integration tests/python/api/test_python_bindings.py \
			--ignore=tests/python/integration/test_validation.py --ignore=tests/python/integration/test_multi_gpu.py

check-gpu-memcheck: project_gpu
	$(PYTEST) --require-gpu --memcheck tests/python/integration/test_column_storage.py tests/python/integration/test_checkpoint.py::test_restart_without_snapshots

check-multi-gpu: project_gpu
	$(PYTEST) --require-gpu --gpus $(PEERS) tests/python/integration/test_multi_gpu.py

check-gpu-parity:
	PYTHONPATH="src/python:tests/python$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -c 'from resident_cases import linked_reference; linked_reference()'
	$(MAKE) project_gpu
	$(PYTEST) --require-gpu --check-linked tests/python/integration/test_replay.py::test_linked_parity

check-precision: TEST_PROGRAM := $(call register_test,test_precision)
check-precision-gpu: TEST_PROGRAM := test_precision_gpu
check-precision check-precision-gpu:
	$(MAKE) PRECISION=fp64 $(BUILD_ROOT)/fp64$(SLOT_SUFFIX)/$(TEST_PROGRAM)
	$(MAKE) PRECISION=fp32 $(BUILD_ROOT)/fp32$(SLOT_SUFFIX)/$(TEST_PROGRAM)
	$(PYTHON) tests/python/tools/compare_precision.py $(BUILD_ROOT)/fp64$(SLOT_SUFFIX)/$(TEST_PROGRAM) $(BUILD_ROOT)/fp32$(SLOT_SUFFIX)/$(TEST_PROGRAM)

TIDY_SOURCES := $(patsubst $(BUILD)/%.o,%.cpp,$(MAIN) $(APP) $(FIELD) $(TEST_OBJECTS)) $(CORE)/python_module.cpp tools/architecture/check.cpp tests/cpp/test_contracts.cpp
TIDY_TARGETS := $(addprefix tidy/,$(TIDY_SOURCES))

.PHONY: $(TIDY_TARGETS)
tidy-unused: $(TIDY_TARGETS)
tidy/$(CORE)/python_module.cpp: TIDY_PYTHON_FLAGS = -I"$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))')" -DPy_LIMITED_API=0x030A0000
NATIVE_TEST_TIDY := $(addprefix tidy/tests/cpp/,$(addsuffix .cpp,$(CHECKS)))
$(NATIVE_TEST_TIDY): | $(GTEST_HEADER)
$(NATIVE_TEST_TIDY): TIDY_TEST_FLAGS = $(GTEST_FLAGS)
$(TIDY_TARGETS): tidy/%: %
	$(CLANG_TIDY) --checks='-*,clang-diagnostic-unused-*,clang-analyzer-deadcode.DeadStores,bugprone-use-after-move,misc-unused-alias-decls,misc-unused-using-decls' \
	    --warnings-as-errors='*' --header-filter='(^|/)($(CORE)|tools/architecture)/' $< \
	    -- -std=c++20 -Wunused-function -Wunused-but-set-variable -Wunused-private-field \
	    -I$(CORE) -I. -I$(BUILD) $(FLATBUFFERS_FLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) $(YAML_CFLAGS) $(TIDY_PYTHON_FLAGS) $(TIDY_TEST_FLAGS)

$(TEST_OBJECTS) $(KOKKOS_COMPONENTS): $(TEST_RULES)

.SECONDARY: $(HOST) $(KOKKOS_COMPONENTS) $(TEST_OBJECTS)
-include $(patsubst %.o,%.d,$(HOST) $(KOKKOS_COMPONENTS) $(TEST_OBJECTS) $(GTEST_OBJECTS))

# Host calls into shared lifecycle code need the backend compiler and headers.
.PHONY: check-resident
check-resident: $(BUILD)/$(call register_test,test_resident_protein)
	$< --gtest_fail_if_no_test_linked

check-kokkos: check-resident
$(BUILD)/test_resident_protein: $(BUILD)/tests/cpp/test_resident_protein.o $(GTEST_OBJECTS) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) -o $@

$(BUILD)/tests/cpp/test_resident_protein.o: tests/cpp/test_resident_protein.cpp $(DEVICE_STAMP) $(GTEST_HEADER) $(KOKKOS_CORE)
	@mkdir -p $(@D)
	$(GPU_CXX) $(GPU_WARNINGS) $(GPU_CPPFLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) $(GTEST_FLAGS) -I$(CORE) -MMD -MP $(if $(filter cuda,$(BACKEND)),-x cu) -c $< -o $@

-include $(BUILD)/tests/cpp/test_resident_protein.d

# Link only the host preparation path, without requiring a device runtime.
comma := ,
GOLDEN := $(BUILD)/schema-golden
GOLDEN_OBJS := $(patsubst $(BUILD)/%.o,$(GOLDEN)/%.o,$(APP) $(FIELD)) $(GOLDEN)/tests/cpp/$(call register_test,components/prepared_model).o
$(GOLDEN)/%.o: %.cpp $(ENGINE_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(FLATBUFFERS_FLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) $(HOST_WARNINGS) -O0 -ffp-contract=off -DPHYSICELL_CAPTURE_PREPARED -ffunction-sections -fdata-sections -MMD -MP -c $< -o $@

$(GOLDEN)/capture: $(GOLDEN_OBJS) $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(if $(filter Darwin,$(shell uname -s)),-Wl$(comma)-dead_strip,-Wl$(comma)--gc-sections) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -pthread -o $@

.PHONY: check-schema-golden check-example-pairs
check-schema-golden: $(GOLDEN)/capture $(AUDIT)
	PHYSICELL_GOLDEN_PRECISION=$(PRECISION) PHYSICELL_CAPTURE="$(abspath $<)" \
	    PHYSICELL_CONFIG_AUDIT="$(abspath $(AUDIT))" $(PYTEST) \
	    tests/python/integration/test_schema_migration.py tests/python/integration/test_example_pairs.py

check-example-pairs: $(AUDIT)
	PHYSICELL_CONFIG_AUDIT="$(abspath $(AUDIT))" $(PYTEST) tests/python/integration/test_example_pairs.py -k authored

-include $(GOLDEN_OBJS:.o=.d)
