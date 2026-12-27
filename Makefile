.DEFAULT_GOAL := all
CORE := src/core

# Engine & Python Extension

ifneq ($(PHYSICELL_CPP),)
CXX := $(PHYSICELL_CPP)
endif

ifeq ($(shell uname -s),Darwin)
ifeq ($(origin CXX),default)
CXX := clang++
endif
endif

CXXFLAGS ?= -O3 -march=native -std=c++20
FLATBUFFERS_FLAGS := -isystem third_party/flatbuffers/include -Isrc/generated/cpp
HOST_WARNINGS := -Werror=unused-function
NVCC ?= nvcc
NVCC_FLAGS ?= -O3 -std=c++20
PYTHON ?= python3
PYTHON_LIMITED_FLAGS = -I$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))') -DPy_LIMITED_API=0x030A0000
CUDA_DEV_ARCH ?= 86
YAML_CFLAGS ?= $(shell pkg-config --cflags yaml-0.1 2>/dev/null)
YAML_LIBS ?= $(shell pkg-config --libs yaml-0.1 2>/dev/null || echo -lyaml)
PRECISION ?= fp32
ifeq ($(PRECISION),fp32)
PRECISION_FLAGS := -DPHYSICELL_FP32=1
else ifeq ($(PRECISION),fp64)
PRECISION_FLAGS := -DPHYSICELL_FP32=0
else
$(error PRECISION must be fp32 or fp64)
endif

SLOT_BITS ?= 32
ifeq ($(SLOT_BITS),64)
PRECISION_FLAGS += -DPHYSICELL_WIDE_SLOTS=1
SLOT_SUFFIX := -wide
else ifneq ($(SLOT_BITS),32)
$(error SLOT_BITS must be 32 or 64)
endif
BACKEND ?= cuda
KOKKOS_ARCH ?= TURING75
KOKKOS_SRC ?= build/kokkos-src
KOKKOS_BUILD = build/kokkos-$(BACKEND)$(if $(filter cuda,$(BACKEND)),-$(KOKKOS_ARCH))
KOKKOS_PREFIX ?= $(abspath $(KOKKOS_BUILD)/install)
KOKKOS_OPTIONS := -DCMAKE_INSTALL_PREFIX=$(KOKKOS_PREFIX) -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=Release
KOKKOS_CORE := $(KOKKOS_PREFIX)/lib/libkokkoscore.a
KOKKOS_HEADER := $(KOKKOS_PREFIX)/include/Kokkos_Core.hpp
ifeq ($(origin KOKKOS_PREFIX),file)
KOKKOS_INSTALL_STAMP := $(KOKKOS_BUILD)/.installed
KOKKOS_DEPS := $(KOKKOS_CORE) $(KOKKOS_HEADER) $(KOKKOS_INSTALL_STAMP)
else
KOKKOS_DEPS := $(KOKKOS_CORE) $(KOKKOS_HEADER)
endif
GPU_CPPFLAGS := -DPHYSICELL_KOKKOS -DPHYSICELL_EXPECT_$(BACKEND) -isystem $(KOKKOS_PREFIX)/include
GPU_LIBS := -L$(KOKKOS_PREFIX)/lib -lkokkoscontainers -lkokkoscore -ldl
GPU_SHARED := -shared
ifeq ($(BACKEND),sycl)
BUILD_ROOT := build/sycl
SYCL_CXX ?= icpx
SYCL_FLAGS ?= -O3 -std=c++20 -fsycl -ffp-contract=off
GPU_WARNINGS := -Werror=unused-variable -Werror=unused-but-set-variable
GPU_CXX = $(SYCL_CXX) $(SYCL_FLAGS) -pthread
KOKKOS_OPTIONS += -DCMAKE_CXX_COMPILER=$(SYCL_CXX) -DKokkos_ENABLE_SYCL=ON
else ifeq ($(BACKEND),cuda)
BUILD_ROOT := build
GPU_WARNINGS := -Xcompiler=-Werror=unused-variable,-Werror=unused-but-set-variable
GPU_CXX = $(NVCC) $(NVCC_FLAGS) --extended-lambda --expt-relaxed-constexpr -Xcompiler=-pthread
GPU_LIBS += $(CUDALIBS) -lcuda
GPU_SHARED += -cudart=static
KOKKOS_OPTIONS += -DCMAKE_CXX_COMPILER=$(abspath $(KOKKOS_SRC))/bin/nvcc_wrapper -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_$(KOKKOS_ARCH)=ON
else
$(error BACKEND must be cuda or sycl)
endif
GPU_LINK = $(GPU_CXX)
BUILD := $(BUILD_ROOT)/$(PRECISION)$(SLOT_SUFFIX)
export PHYSICELL_BACKEND := $(if $(filter sycl,$(BACKEND)),xpu,cuda)
HOST_STAMP := $(BUILD)/host-compile-settings
DEVICE_STAMP := $(BUILD)/device-compile-settings
PYTHON_STAMP := $(BUILD)/python-compile-settings
HOST_LINK_STAMP := $(BUILD)/host-link-settings
DEVICE_LINK_STAMP := $(BUILD)/device-link-settings

# Capture global values before target-specific flags propagate to prerequisites.
STAMP_CPPFLAGS := $(CPPFLAGS)
STAMP_PRECISION := $(PRECISION_FLAGS)
STAMP_HOST_COMPILE := $(CXX) $(CXXFLAGS) $(HOST_WARNINGS)
STAMP_DEVICE_COMPILE := $(GPU_CXX) $(GPU_CPPFLAGS) $(GPU_WARNINGS)
STAMP_YAML_CFLAGS := $(YAML_CFLAGS)
STAMP_PYTHON_CFLAGS := $(PYTHON_CFLAGS)
STAMP_HOST_LINK := $(CXX)
STAMP_DEVICE_LINK := $(GPU_LINK) $(GPU_SHARED)
STAMP_GPU_LIBS := $(GPU_LIBS)
STAMP_YAML_LIBS := $(YAML_LIBS)
STAMP_LDFLAGS := $(LDFLAGS)
STAMP_LDLIBS := $(LDLIBS)
export STAMP_CPPFLAGS STAMP_PRECISION STAMP_HOST_COMPILE STAMP_DEVICE_COMPILE
export STAMP_YAML_CFLAGS STAMP_PYTHON_CFLAGS STAMP_HOST_LINK STAMP_DEVICE_LINK
export STAMP_GPU_LIBS STAMP_YAML_LIBS STAMP_LDFLAGS STAMP_LDLIBS

FIELD := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(CORE)/simulation/field/host/*.cpp))
CELL_INPUT_DIRS := $(CORE)/simulation/cell/input \
    $(addprefix $(CORE)/simulation/cell/input/,expression fate metabolism replication rules) \
    $(CORE)/simulation/intracellular/input $(CORE)/simulation/mechanics/input
SETUP_DIRS := $(CORE)/simulation/population/setup $(CORE)/simulation/field/setup \
    $(CORE)/simulation/intracellular/setup $(addprefix $(CORE)/simulation/intracellular/setup/,expression fate replication) \
    $(CORE)/simulation/cell/metabolism/setup $(CORE)/simulation/cell/rules/setup
HOST_DIRS := $(CORE)/simulation/cell/model $(CELL_INPUT_DIRS) $(SETUP_DIRS) \
    $(CORE)/simulation/population/input $(CORE)/simulation/field/input $(CORE)/simulation/run $(CORE)/simulation/run/input \
    $(CORE)/io/input $(CORE)/io/snapshot $(CORE)/io/checkpoint $(CORE)/simulation/numerics
APP := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(addsuffix /*.cpp,$(HOST_DIRS))))
MAIN := $(BUILD)/$(CORE)/main.o
KOKKOS_COMPONENTS := $(BUILD)/tests/cpp/components/components.o
GPU_RUNTIME := $(BUILD)/$(CORE)/gpu/context.o $(BUILD)/$(CORE)/gpu/$(BACKEND)/context.o \
               $(BUILD)/$(CORE)/gpu/multi_gpu/device_group.o
FIELD_DIRS := $(CORE)/simulation/field/device $(addprefix $(CORE)/simulation/field/device/,boundary chemistry diffusion fluid mesh)
POPULATION_DIRS := $(CORE)/simulation/spatial $(CORE)/simulation/population \
    $(addprefix $(CORE)/simulation/population/,lifecycle lifecycle/lineage lifecycle/removal lifecycle/seeding \
    output/capture output/restart phenotype transport transport/membrane) \
    $(CORE)/simulation/intracellular/population $(CORE)/simulation/mechanics/population
KOKKOS_FIELD := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(addsuffix /*.cpp,$(FIELD_DIRS))))
KOKKOS_POPULATION := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(addsuffix /*.cpp,$(POPULATION_DIRS))))
KOKKOS_ENGINE := $(KOKKOS_POPULATION) $(KOKKOS_FIELD) $(GPU_RUNTIME)
.PHONY: all gpu project_gpu clean force-toolchain-settings
all: project_gpu
gpu: project_gpu

project_gpu: $(BUILD)/project_gpu
	cp -f $< $@

$(BUILD)/project_gpu: $(MAIN) $(APP) $(FIELD) $(KOKKOS_ENGINE) $(KOKKOS_DEPS) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) $(YAML_LIBS) -o $@

.PHONY: cuda-dev python-extension
cuda-dev:
	$(MAKE) BACKEND=cuda KOKKOS_ARCH=AMPERE$(CUDA_DEV_ARCH) BUILD="$(BUILD)/cuda-dev-sm$(CUDA_DEV_ARCH)" \
		CXXFLAGS="-O0 -std=c++20 -fPIC" \
		NVCC_FLAGS="-O0 -std=c++20 -arch=sm_$(CUDA_DEV_ARCH) --Ofast-compile=max -Xcompiler=-fPIC" \
		PYTHON_CFLAGS="$(PYTHON_LIMITED_FLAGS)" \
		"$(BUILD)/cuda-dev-sm$(CUDA_DEV_ARCH)/project_gpu" "$(BUILD)/cuda-dev-sm$(CUDA_DEV_ARCH)/_native.so"

python-extension: $(BUILD)/_native.so

$(BUILD)/$(CORE)/python_module.o: $(PYTHON_STAMP)
$(BUILD)/$(CORE)/python_module.o: CPPFLAGS += $(PYTHON_CFLAGS)
$(BUILD)/_native.so: $(BUILD)/$(CORE)/python_module.o $(APP) $(FIELD) $(KOKKOS_ENGINE) $(KOKKOS_DEPS) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(GPU_SHARED) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) $(YAML_LIBS) -o $@

$(BUILD)/$(CORE)/io/input/yaml_config.o: CPPFLAGS += $(YAML_CFLAGS)
$(BUILD)/$(CORE)/io/snapshot/snapshot.o: CPPFLAGS += -pthread

$(HOST_STAMP): STAMP_KEYS := HOST_COMPILE CPPFLAGS PRECISION YAML_CFLAGS
$(DEVICE_STAMP): STAMP_KEYS := DEVICE_COMPILE CPPFLAGS PRECISION
$(PYTHON_STAMP): STAMP_KEYS := PYTHON_CFLAGS
$(HOST_LINK_STAMP): STAMP_KEYS := HOST_LINK LDFLAGS LDLIBS
$(DEVICE_LINK_STAMP): STAMP_KEYS := DEVICE_LINK LDFLAGS GPU_LIBS YAML_LIBS

# Make 3.81 compares timestamps at one-second resolution on macOS.
$(HOST_STAMP) $(DEVICE_STAMP) $(PYTHON_STAMP) $(HOST_LINK_STAMP) $(DEVICE_LINK_STAMP): force-toolchain-settings
	@mkdir -p $(@D)
	@set -e; \
	tmp='$@.tmp.'$$$$; \
	trap 'rm -f "$$tmp"' 0; \
	for key in $(STAMP_KEYS); do \
	    value=$$(printenv "STAMP_$$key"); \
	    printf '%s %s\n%s\n' "$$key" "${#value}" "$$value"; \
	done > "$$tmp"; \
	if cmp -s "$$tmp" "$@"; then :; else \
	    if test -f "$@"; then sleep 1; touch "$$tmp"; fi; \
	    mv -f "$$tmp" "$@"; \
	fi

$(BUILD)/%.o: %.cpp Makefile $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(FLATBUFFERS_FLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) $(HOST_WARNINGS) -MMD -MP -c $< -o $@

ifeq ($(origin KOKKOS_PREFIX),file)
$(KOKKOS_SRC)/CMakeLists.txt:
	@mkdir -p $(dir $(KOKKOS_SRC))
	git clone --depth 1 --branch 5.3.1 https://github.com/kokkos/kokkos.git $(KOKKOS_SRC)
	test "$$(git -C $(KOKKOS_SRC) rev-parse HEAD)" = ede7b0af80069e31121da93db0b9c16e31bfae9c

$(KOKKOS_INSTALL_STAMP): $(KOKKOS_SRC)/CMakeLists.txt
	cmake -S $(KOKKOS_SRC) -B $(KOKKOS_BUILD) $(KOKKOS_OPTIONS) -DCMAKE_INSTALL_LIBDIR=lib
	+cmake --build $(KOKKOS_BUILD) --target install
	@test -f $(KOKKOS_CORE)
	@test -f $(KOKKOS_HEADER)
	@touch $@

$(KOKKOS_CORE) $(KOKKOS_HEADER): $(KOKKOS_INSTALL_STAMP)
endif

$(KOKKOS_ENGINE) $(KOKKOS_COMPONENTS): $(BUILD)/%.o: %.cpp Makefile $(DEVICE_STAMP) $(KOKKOS_DEPS)
	@mkdir -p $(@D)
	$(GPU_CXX) $(GPU_WARNINGS) $(GPU_CPPFLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) -I$(CORE) -MMD -MP $(if $(filter cuda,$(BACKEND)),-x cu) -c $< -o $@

clean:
	rm -rf build project project_gpu

-include $(patsubst %.o,%.d,$(MAIN) $(APP) $(FIELD) $(KOKKOS_ENGINE))
-include $(BUILD)/$(CORE)/python_module.d

# FlatBuffers Codegen

LOCAL_FLATC := build/flatbuffers/bin/flatc

.PHONY: install-flatc flatbuffers
install-flatc:
	tools/codegen/install_flatc.sh

flatbuffers:
	@compiler=$$(tools/codegen/install_flatc.sh) && FLATC="$$compiler" $(PYTHON) tools/codegen/generate_flatbuffers.py

# Tests, Lint & Verification

CLANG_TIDY ?= clang-tidy
PYTEST = $(PYTHON) -m pytest -q
PEERS ?= 2

.PHONY: check check-molecular check-analysis check-models check-gpu check-gpu-memcheck check-multi-gpu check-gpu-parity check-precision check-precision-gpu tidy-unused

HOST := $(BUILD)/tests/cpp/components/components_host.o
REGULATION_TEST := primitives/regulation/test_regulation
# Record tests outside CHECKS where their build or run target uses them.
SPECIAL_TESTS :=
register_test = $(eval SPECIAL_TESTS += $(1))$(1)
CHECKS := test_architecture test_flatbuffers test_lattice test_diffusion test_diffusion_integration test_positions test_temporal_chemotaxis test_matlab test_population_limits test_snapshot_ids test_checkpoint_archive test_metabolism test_molecular_checkpoint $(REGULATION_TEST)
KOKKOS_CHECKS := test_diffusion test_diffusion_integration test_positions test_temporal_chemotaxis
GTEST_SRC ?= build/googletest-src
GTEST_SOURCE := $(GTEST_SRC)/googletest
GTEST_HEADER := $(GTEST_SOURCE)/include/gtest/gtest.h
GTEST_FLAGS := -isystem $(GTEST_SOURCE)/include
GTEST_OBJECTS := $(addprefix $(BUILD)/googletest/,gtest-all.o gtest_main.o)
NATIVE_TEST_OBJECTS := $(addprefix $(BUILD)/tests/cpp/,$(addsuffix .o,$(CHECKS)))
TEST_OBJECTS := $(addprefix $(BUILD)/tests/cpp/,$(addsuffix .o,$(CHECKS) test_repeated_runs test_precision schema_reader))

$(HOST): tests/cpp/components/components.cpp Makefile $(HOST_STAMP)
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

$(GTEST_OBJECTS): $(BUILD)/googletest/%.o: $(GTEST_HEADER) Makefile $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(GTEST_FLAGS) -I$(GTEST_SOURCE) $(CXXFLAGS) -pthread -MMD -MP -c $(GTEST_SOURCE)/src/$*.cc -o $@

$(NATIVE_TEST_OBJECTS): $(BUILD)/tests/cpp/%.o: tests/cpp/%.cpp Makefile $(HOST_STAMP) $(GTEST_HEADER)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(FLATBUFFERS_FLAGS) $(GTEST_FLAGS) $(PRECISION_FLAGS) -I$(CORE) $(CXXFLAGS) $(HOST_WARNINGS) -pthread -MMD -MP -c $< -o $@

$(addprefix $(BUILD)/,$(CHECKS)) $(addprefix $(BUILD)/,$(addsuffix _gpu,$(KOKKOS_CHECKS))): $(GTEST_OBJECTS)
$(addprefix $(BUILD)/,$(CHECKS)): LDLIBS += -pthread

$(BUILD)/test_diffusion_integration $(BUILD)/test_diffusion_integration_gpu: $(BUILD)/$(CORE)/simulation/numerics/vector_math.o
$(BUILD)/tests/cpp/schema_reader.o: tests/cpp/schema_reader.cpp Makefile $(HOST_STAMP)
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
    $(BUILD)/$(CORE)/simulation/cell/input/fate/cycle.o \
    $(addprefix $(BUILD)/$(CORE)/simulation/cell/model/,cell_definitions.o constants.o custom.o cycle.o phenotype.o standard_models.o) \
    $(BUILD)/$(CORE)/simulation/field/host/mesh.o \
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

$(BUILD)/%_gpu: $(BUILD)/tests/cpp/%.o $(KOKKOS_COMPONENTS) $(KOKKOS_FIELD) $(BUILD)/$(CORE)/simulation/field/host/liquid_delivery.o $(GPU_RUNTIME) $(KOKKOS_DEPS) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) -o $@

AUDIT := $(BUILD)/architecture
AUDIT_HEADERS := $(wildcard tools/architecture/*.h)
$(AUDIT): tools/architecture/check.cpp $(AUDIT_HEADERS) $(HOST_STAMP) Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(YAML_CFLAGS) $(CXXFLAGS) $(HOST_WARNINGS) $< $(LDFLAGS) $(YAML_LIBS) -o $@

$(BUILD)/test_architecture: $(BUILD)/tests/cpp/test_architecture.o $(BUILD)/tests/cpp/$(call register_test,test_contracts).o $(HOST_LINK_STAMP)
	$(CXX) $(LDFLAGS) $(filter %.o,$^) $(LDLIBS) $(YAML_LIBS) -o $@

$(BUILD)/tests/cpp/test_architecture.o: CPPFLAGS += -I. $(YAML_CFLAGS)
$(BUILD)/tests/cpp/test_contracts.o: tests/cpp/test_contracts.cpp $(HOST_STAMP) Makefile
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
	$(AUDIT) config-examples
	$(PYTHON) -m tools.architecture.check_config_python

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
	$(PYTEST) tests/python/tools/test_documented_commands.py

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
	$(PYTEST) tests/python/api/test_snapshot.py tests/python/tools/test_lattice.py tests/python/tools/test_converter.py tests/python/tools/test_drift_speed.py

check-models: project_gpu
	SLOT_BITS=$(SLOT_BITS) $(PYTEST) --require-native -m native_yaml tests/python/integration

$(BUILD)/test_repeated_runs_gpu: $(BUILD)/tests/cpp/test_repeated_runs.o $(APP) $(FIELD) $(KOKKOS_ENGINE) $(KOKKOS_DEPS) $(DEVICE_LINK_STAMP)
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

$(TEST_OBJECTS) $(KOKKOS_COMPONENTS): Makefile

.SECONDARY: $(HOST) $(KOKKOS_COMPONENTS) $(TEST_OBJECTS)
-include $(patsubst %.o,%.d,$(HOST) $(KOKKOS_COMPONENTS) $(TEST_OBJECTS) $(GTEST_OBJECTS))

# Host calls into shared lifecycle code need the backend compiler and headers.
.PHONY: check-resident
check-resident: $(BUILD)/$(call register_test,test_resident_protein) $(BUILD)/$(call register_test,test_temporal_adaptation)
	@set -e; for test in $^; do "$$test" --gtest_fail_if_no_test_linked; done

check-kokkos: check-resident
$(BUILD)/test_resident_protein: $(BUILD)/tests/cpp/test_resident_protein.o $(GTEST_OBJECTS) $(KOKKOS_DEPS) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) -o $@

$(BUILD)/tests/cpp/test_resident_protein.o: tests/cpp/test_resident_protein.cpp $(DEVICE_STAMP) $(GTEST_HEADER) $(KOKKOS_DEPS)
	@mkdir -p $(@D)
	$(GPU_CXX) $(GPU_WARNINGS) $(GPU_CPPFLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) $(GTEST_FLAGS) -I$(CORE) -MMD -MP $(if $(filter cuda,$(BACKEND)),-x cu) -c $< -o $@

$(BUILD)/test_temporal_adaptation: $(BUILD)/tests/cpp/test_temporal_adaptation.o $(GTEST_OBJECTS) $(KOKKOS_DEPS) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) -o $@

$(BUILD)/tests/cpp/test_temporal_adaptation.o: tests/cpp/test_temporal_adaptation.cpp $(DEVICE_STAMP) $(GTEST_HEADER) $(KOKKOS_DEPS)
	@mkdir -p $(@D)
	$(GPU_CXX) $(GPU_WARNINGS) $(GPU_CPPFLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) $(GTEST_FLAGS) -I$(CORE) -MMD -MP $(if $(filter cuda,$(BACKEND)),-x cu) -c $< -o $@

-include $(BUILD)/tests/cpp/test_resident_protein.d
-include $(BUILD)/tests/cpp/test_temporal_adaptation.d

.PHONY: check-example-pairs
check-example-pairs: $(AUDIT)
	PHYSICELL_CONFIG_AUDIT="$(abspath $(AUDIT))" $(PYTEST) tests/python/integration/test_example_pairs.py -k authored
