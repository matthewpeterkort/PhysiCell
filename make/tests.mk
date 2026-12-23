# Host, device, and Python verification.
TEST_RULES := make/tests.mk

CLANG_TIDY ?= clang-tidy
PYTEST = $(PYTHON) -m pytest -q
PEERS ?= 2

.PHONY: check check-molecular check-analysis check-models check-gpu check-gpu-memcheck check-multi-gpu check-gpu-parity check-precision check-precision-gpu tidy-unused

HOST := $(BUILD)/tests/cpp/components/components_host.o
REGULATION_TEST := primitives/regulation/test_regulation
CHECKS := test_diffusion test_diffusion_integration test_positions test_matlab test_population_limits test_snapshot_ids test_checkpoint_archive test_metabolism test_molecular_checkpoint $(REGULATION_TEST)
KOKKOS_CHECKS := test_diffusion test_diffusion_integration test_positions
GTEST_SRC ?= build/googletest-src
GTEST_SOURCE := $(GTEST_SRC)/googletest
GTEST_HEADER := $(GTEST_SOURCE)/include/gtest/gtest.h
GTEST_FLAGS := -isystem $(GTEST_SOURCE)/include
GTEST_OBJECTS := $(addprefix $(BUILD)/googletest/,gtest-all.o gtest_main.o)
NATIVE_TEST_OBJECTS := $(addprefix $(BUILD)/tests/cpp/,$(addsuffix .o,$(CHECKS)))
TEST_OBJECTS := $(addprefix $(BUILD)/tests/cpp/,$(addsuffix .o,$(CHECKS) test_repeated_runs test_precision))

$(HOST): tests/cpp/components/components.cpp $(ENGINE_RULES) $(TEST_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(PRECISION_FLAGS) -Isrc $(CXXFLAGS) -MMD -MP -c $< -o $@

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
	$(CXX) $(CPPFLAGS) $(GTEST_FLAGS) $(PRECISION_FLAGS) -Isrc $(CXXFLAGS) $(HOST_WARNINGS) -pthread -MMD -MP -c $< -o $@

$(addprefix $(BUILD)/,$(CHECKS)) $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS))): $(GTEST_OBJECTS)
$(addprefix $(BUILD)/,$(CHECKS)): LDLIBS += -pthread

$(BUILD)/test_diffusion_integration $(BUILD)/test_diffusion_integration_gpu: $(BUILD)/src/simulation/numerics/vector_math.o
$(BUILD)/test_checkpoint_archive: $(BUILD)/tests/cpp/test_checkpoint_archive.o $(BUILD)/src/io/checkpoint/archive.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) -o $@

$(BUILD)/test_matlab: $(BUILD)/src/simulation/field/host/matlab.o
$(BUILD)/test_snapshot_ids: $(BUILD)/tests/cpp/test_snapshot_ids.o $(BUILD)/src/io/snapshot/snapshot_ids.o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) -o $@

$(BUILD)/%: $(BUILD)/tests/cpp/%.o $(HOST) $(HOST_LINK_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) -o $@

$(BUILD)/%_gpu: $(BUILD)/tests/cpp/%.o $(KOKKOS_COMPONENTS) $(KOKKOS_FIELD) $(BUILD)/src/simulation/field/host/liquid_delivery.o $(GPU_RUNTIME) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) -o $@

check: $(addprefix $(BUILD)/,$(CHECKS))
	@set -e; for test in $(addprefix $(BUILD)/,$(CHECKS)); do "$$test" --gtest_fail_if_no_test_linked; done

check-molecular: $(BUILD)/test_molecular_checkpoint $(BUILD)/$(REGULATION_TEST)
	@set -e; for test in $^; do "$$test" --gtest_fail_if_no_test_linked; done

.PHONY: check-boundaries
check-boundaries:
	@$(PYTHON) scripts/check_boundaries.py --backend $(BACKEND) \
		--host $(patsubst $(BUILD)/%.o,%.cpp,$(MAIN) $(APP) $(FIELD)) src/python_module.cpp \
		--device $(patsubst $(BUILD)/%.o,%.cpp,$(KOKKOS_ENGINE))
	@set -e; for header in $$(find src/simulation/primitives -name '*.h'); do \
		for fp32 in 0 1; do printf '#include "%s"\n' "$$header" | \
			$(CXX) $(CPPFLAGS) -std=c++20 -Isrc -DPHYSICELL_FP32=$$fp32 -x c++ -fsyntax-only -; done; done
	PYTHONPATH="python:tests/python$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTEST) tests/python/tools/test_boundaries.py tests/python/tools/test_gpu_boundaries.py tests/python/tools/test_study_config.py tests/python/api/test_well_study.py tests/python/api/test_composition.py

check-analysis:
	$(PYTEST) tests/python/api/test_snapshot.py tests/python/tools/test_lattice.py tests/python/tools/test_converter.py

check-models: project_gpu
	SLOT_BITS=$(SLOT_BITS) $(PYTEST) tests/python/integration/test_validation.py

$(BUILD)/test_repeated_runs_gpu: $(BUILD)/tests/cpp/test_repeated_runs.o $(APP) $(FIELD) $(KOKKOS_ENGINE) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) $(YAML_LIBS) -o $@

.PHONY: check-kokkos
check-kokkos: project_gpu $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS)))
	@set -e; for test in $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS))); do "$$test" --gtest_fail_if_no_test_linked; done

check-gpu:
	$(MAKE) check-gpu-with-bindings BUILD="$(BUILD)/gpu-tests" CXXFLAGS="$(CXXFLAGS) -fPIC" \
		NVCC_FLAGS="$(NVCC_FLAGS) -Xcompiler=-fPIC" \
		SYCL_FLAGS="$(SYCL_FLAGS) -fPIC" \
		PYTHON_CFLAGS="$(PYTHON_LIMITED_FLAGS)"

.PHONY: check-gpu-with-bindings
check-gpu-with-bindings: check-kokkos $(BUILD)/test_repeated_runs_gpu python-extension
	./project_gpu
	PHYSICELL_TEST_EXTENSION="$(abspath $(BUILD)/_native.so)" \
		$(PYTEST) --require-gpu --build-dir $(BUILD) tests/python/integration/test_resident_model.py tests/python/integration/test_replay.py tests/python/integration/test_checkpoint.py \
		tests/python/integration/test_column_storage.py tests/python/api/test_python_bindings.py \
		tests/python/integration/test_metabolism_run.py tests/python/integration/test_well_run.py tests/python/integration/test_multilayer_run.py \
		tests/python/integration/test_liquid_run.py tests/python/integration/test_column_run.py tests/python/integration/test_field_capacity.py \
		tests/python/integration/test_culture_run.py tests/python/integration/test_delivery_run.py tests/python/integration/test_well_geometry.py \
		tests/python/integration/test_reservoir_run.py tests/python/integration/test_gene_expression_run.py tests/python/integration/test_mitosis_run.py \
		tests/python/integration/test_intracellular_chemistry_run.py tests/python/integration/test_protein_synthesis_run.py \
		tests/python/integration/test_well_workloads.py tests/python/integration/test_compartments.py tests/python/integration/test_feedback.py \
		tests/python/integration/test_glioblastoma.py -k "not peer_treatment"

check-gpu-memcheck: project_gpu
	$(PYTEST) --require-gpu --memcheck tests/python/integration/test_column_storage.py tests/python/integration/test_checkpoint.py::test_restart_without_snapshots \
		tests/python/integration/test_glioblastoma.py::test_docking_before_and_after_a_kill

check-multi-gpu: project_gpu
	$(PYTEST) --require-gpu --gpus $(PEERS) tests/python/integration/test_multi_gpu.py tests/python/integration/test_glioblastoma.py::test_peer_treatment

check-gpu-parity:
	PYTHONPATH="tests/python$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -c 'from resident_cases import linked_reference; linked_reference()'
	$(MAKE) project_gpu
	$(PYTEST) --require-gpu --check-linked tests/python/integration/test_replay.py::test_linked_parity

check-precision: TEST_PROGRAM := test_precision
check-precision-gpu: TEST_PROGRAM := test_precision_gpu
check-precision check-precision-gpu:
	$(MAKE) PRECISION=fp64 $(BUILD_ROOT)/fp64$(SLOT_SUFFIX)/$(TEST_PROGRAM)
	$(MAKE) PRECISION=fp32 $(BUILD_ROOT)/fp32$(SLOT_SUFFIX)/$(TEST_PROGRAM)
	$(PYTHON) tests/python/tools/compare_precision.py $(BUILD_ROOT)/fp64$(SLOT_SUFFIX)/$(TEST_PROGRAM) $(BUILD_ROOT)/fp32$(SLOT_SUFFIX)/$(TEST_PROGRAM)

TIDY_SOURCES := $(patsubst $(BUILD)/%.o,%.cpp,$(MAIN) $(APP) $(FIELD) $(TEST_OBJECTS)) src/python_module.cpp
TIDY_TARGETS := $(addprefix tidy/,$(TIDY_SOURCES))

.PHONY: $(TIDY_TARGETS)
tidy-unused: $(TIDY_TARGETS)
tidy/src/python_module.cpp: TIDY_PYTHON_FLAGS = -I"$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))')" -DPy_LIMITED_API=0x030A0000
NATIVE_TEST_TIDY := $(addprefix tidy/tests/cpp/,$(addsuffix .cpp,$(CHECKS)))
$(NATIVE_TEST_TIDY): | $(GTEST_HEADER)
$(NATIVE_TEST_TIDY): TIDY_TEST_FLAGS = $(GTEST_FLAGS)
$(TIDY_TARGETS): tidy/%: % | $(CATALOG)
	$(CLANG_TIDY) --checks='-*,clang-diagnostic-unused-*,clang-analyzer-deadcode.DeadStores,bugprone-use-after-move,misc-unused-alias-decls,misc-unused-using-decls' \
	    --warnings-as-errors='*' --header-filter='(^|/)src/' $< \
	    -- -std=c++20 -Wunused-function -Wunused-but-set-variable -Wunused-private-field \
	    -Isrc -I. -I$(BUILD) $(CPPFLAGS) $(PRECISION_FLAGS) $(YAML_CFLAGS) $(TIDY_PYTHON_FLAGS) $(TIDY_TEST_FLAGS)

$(TEST_OBJECTS) $(KOKKOS_COMPONENTS): $(TEST_RULES)

.SECONDARY: $(HOST) $(KOKKOS_COMPONENTS) $(TEST_OBJECTS)
-include $(patsubst %.o,%.d,$(HOST) $(KOKKOS_COMPONENTS) $(TEST_OBJECTS) $(GTEST_OBJECTS))
