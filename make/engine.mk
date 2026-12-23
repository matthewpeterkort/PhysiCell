# PhysiCell engine, CLI, and Python extension.
ENGINE_RULES := make/engine.mk

ifneq ($(PHYSICELL_CPP),)
CXX := $(PHYSICELL_CPP)
endif

ifeq ($(shell uname -s),Darwin)
ifeq ($(origin CXX),default)
CXX := clang++
endif
endif

CXXFLAGS ?= -O3 -march=native -std=c++20
HOST_WARNINGS := -Werror=unused-function
NVCC ?= nvcc
NVCC_FLAGS ?= -O3 -std=c++20
PYTHON ?= python3
PYTHON_LIMITED_FLAGS = -I$$($(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))') -DPy_LIMITED_API=0x030A0000
CUDA_DEV_ARCH ?= 86
YAML_CFLAGS ?= $(shell pkg-config --cflags yaml-0.1)
YAML_LIBS ?= $(shell pkg-config --libs yaml-0.1)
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

# Each directory supplies model.h and device.h. An empty list builds the core alone.
EXTENSIONS ?= $(patsubst %/model.h,%,$(wildcard extensions/*/model.h))
MODULE_DIRS := $(sort $(patsubst %/,%,$(EXTENSIONS)))
MODULE_SOURCES := $(foreach dir,$(MODULE_DIRS),$(wildcard $(dir)/*.cpp))
CATALOG := $(BUILD)/compiled_extensions.h
FIELD := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard src/simulation/field/host/*.cpp))
CELL_INPUT_DIRS := src/simulation/cell/input \
    $(addprefix src/simulation/cell/input/,expression fate metabolism replication rules) \
    src/simulation/intracellular/input src/simulation/mechanics/input
SETUP_DIRS := src/simulation/population/setup src/simulation/field/setup \
    src/simulation/intracellular/setup $(addprefix src/simulation/intracellular/setup/,expression fate replication) \
    src/simulation/cell/metabolism/setup src/simulation/cell/rules/setup
HOST_DIRS := src/simulation/cell/model $(CELL_INPUT_DIRS) $(SETUP_DIRS) \
    src/simulation/population/input src/simulation/field/input src/simulation/run src/simulation/run/input \
    src/io/input src/io/snapshot src/io/checkpoint src/extensions src/simulation/numerics
APP := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(addsuffix /*.cpp,$(HOST_DIRS))) $(MODULE_SOURCES))
MAIN := $(BUILD)/src/main.o
KOKKOS_COMPONENTS := $(BUILD)/tests/cpp/components/components.o
GPU_RUNTIME := $(BUILD)/src/gpu/context.o $(BUILD)/src/gpu/$(BACKEND)/context.o \
               $(BUILD)/src/gpu/multi_gpu/device_group.o
FIELD_DIRS := src/simulation/field/device $(addprefix src/simulation/field/device/,boundary chemistry diffusion fluid mesh)
POPULATION_DIRS := src/simulation/spatial src/simulation/population \
    $(addprefix src/simulation/population/,lifecycle lifecycle/lineage lifecycle/removal lifecycle/seeding \
    output/capture output/restart phenotype transport transport/membrane) \
    src/simulation/intracellular/population src/simulation/mechanics/population src/extensions/device
KOKKOS_FIELD := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(addsuffix /*.cpp,$(FIELD_DIRS))))
KOKKOS_POPULATION := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard $(addsuffix /*.cpp,$(POPULATION_DIRS))))
KOKKOS_ENGINE := $(KOKKOS_POPULATION) $(KOKKOS_FIELD) $(GPU_RUNTIME)
.PHONY: all gpu project_gpu clean force-toolchain-settings
all: project_gpu
gpu: project_gpu

project_gpu: $(BUILD)/project_gpu
	cp -f $< $@

$(BUILD)/project_gpu: $(MAIN) $(APP) $(FIELD) $(KOKKOS_ENGINE) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) $(YAML_LIBS) -o $@

.PHONY: cuda-dev python-extension
cuda-dev:
	$(MAKE) BACKEND=cuda KOKKOS_ARCH=AMPERE$(CUDA_DEV_ARCH) BUILD="$(BUILD)/cuda-dev-sm$(CUDA_DEV_ARCH)" \
		CXXFLAGS="-O0 -std=c++20 -fPIC" \
		NVCC_FLAGS="-O0 -std=c++20 -arch=sm_$(CUDA_DEV_ARCH) --Ofast-compile=max -Xcompiler=-fPIC" \
		PYTHON_CFLAGS="$(PYTHON_LIMITED_FLAGS)" \
		"$(BUILD)/cuda-dev-sm$(CUDA_DEV_ARCH)/project_gpu" "$(BUILD)/cuda-dev-sm$(CUDA_DEV_ARCH)/_native.so"

python-extension: $(BUILD)/_native.so

$(BUILD)/src/python_module.o: $(PYTHON_STAMP)
$(BUILD)/src/python_module.o: CPPFLAGS += $(PYTHON_CFLAGS)
$(BUILD)/_native.so: $(BUILD)/src/python_module.o $(APP) $(FIELD) $(KOKKOS_ENGINE) $(DEVICE_LINK_STAMP)
	$(GPU_LINK) $(GPU_SHARED) $(LDFLAGS) $(filter %.o,$^) $(GPU_LIBS) $(YAML_LIBS) -o $@

$(BUILD)/src/io/input/yaml_config.o: CPPFLAGS += $(YAML_CFLAGS)
$(BUILD)/src/io/snapshot/snapshot.o: CPPFLAGS += -pthread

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

# Only the configuration and launch translation units see the selected model types.
EXTENSION_OBJECTS := $(BUILD)/src/extensions/registry.o \
    $(BUILD)/src/simulation/mechanics/population/advance.o $(BUILD)/src/simulation/population/phenotype/advance.o
$(EXTENSION_OBJECTS): $(CATALOG)
$(EXTENSION_OBJECTS): CPPFLAGS += -I. -I$(BUILD)

empty :=
space := $(empty) $(empty)
comma := ,
MODULE_TYPES := $(addsuffix ::Model,$(notdir $(MODULE_DIRS)))
.PHONY: force-catalog
$(CATALOG): force-catalog
	@mkdir -p $(@D)
	@{ for dir in $(MODULE_DIRS); do \
	       echo "#include \"$$dir/model.h\""; \
	       echo '#ifdef PHYSICELL_KOKKOS'; echo "#include \"$$dir/device.h\""; echo '#endif'; \
	   done; \
	   echo 'namespace BioFVM::extensions { using Installed = Catalog<$(subst $(space),$(comma) ,$(MODULE_TYPES))>; }'; \
	} > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv -f $@.tmp $@

$(BUILD)/%.o: %.cpp $(ENGINE_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(PRECISION_FLAGS) -Isrc $(CXXFLAGS) $(HOST_WARNINGS) -MMD -MP -c $< -o $@

ifeq ($(origin KOKKOS_PREFIX),file)
$(KOKKOS_SRC)/CMakeLists.txt:
	git clone --depth 1 --branch 5.3.1 https://github.com/kokkos/kokkos.git $(KOKKOS_SRC)
	test "$$(git -C $(KOKKOS_SRC) rev-parse HEAD)" = ede7b0af80069e31121da93db0b9c16e31bfae9c

$(KOKKOS_CORE): $(KOKKOS_SRC)/CMakeLists.txt
	cmake -S $(KOKKOS_SRC) -B $(KOKKOS_BUILD) $(KOKKOS_OPTIONS) -DCMAKE_INSTALL_LIBDIR=lib
	+cmake --build $(KOKKOS_BUILD) --target install
endif

$(KOKKOS_ENGINE) $(KOKKOS_COMPONENTS): $(BUILD)/%.o: %.cpp $(ENGINE_RULES) $(DEVICE_STAMP) $(KOKKOS_CORE)
	@mkdir -p $(@D)
	$(GPU_CXX) $(GPU_WARNINGS) $(GPU_CPPFLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) -Isrc -MMD -MP $(if $(filter cuda,$(BACKEND)),-x cu) -c $< -o $@

clean:
	rm -rf build project project_gpu

-include $(patsubst %.o,%.d,$(MAIN) $(APP) $(FIELD) $(KOKKOS_ENGINE))
-include $(BUILD)/src/python_module.d
