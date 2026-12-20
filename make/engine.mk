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
TOOLCHAIN_STAMP := $(BUILD)/toolchain-settings

# Snapshot global settings before target-specific CPPFLAGS can propagate to the stamp.
STAMP_CXX := $(CXX)
STAMP_CPPFLAGS := $(CPPFLAGS) $(GPU_CPPFLAGS)
STAMP_CXXFLAGS := $(CXXFLAGS)
STAMP_HOST_WARNINGS := $(HOST_WARNINGS)
STAMP_NVCC := $(if $(filter sycl,$(BACKEND)),$(SYCL_CXX),$(NVCC))
STAMP_NVCC_FLAGS := $(if $(filter sycl,$(BACKEND)),$(SYCL_FLAGS),$(NVCC_FLAGS)) $(GPU_WARNINGS)
STAMP_LDFLAGS := $(LDFLAGS)
STAMP_CUDALIBS := $(CUDALIBS)
STAMP_YAML_CFLAGS := $(YAML_CFLAGS)
STAMP_YAML_LIBS := $(YAML_LIBS)
STAMP_PRECISION_FLAGS := $(PRECISION_FLAGS)
export STAMP_CXX STAMP_CPPFLAGS STAMP_CXXFLAGS STAMP_HOST_WARNINGS STAMP_NVCC
export STAMP_NVCC_FLAGS STAMP_LDFLAGS STAMP_CUDALIBS STAMP_YAML_CFLAGS STAMP_YAML_LIBS
export STAMP_PRECISION_FLAGS

# Each directory supplies model.h and device.h. An empty list builds the core alone.
EXTENSIONS ?= $(patsubst %/model.h,%,$(wildcard extensions/*/model.h))
MODULE_DIRS := $(sort $(patsubst %/,%,$(EXTENSIONS)))
MODULE_SOURCES := $(foreach dir,$(MODULE_DIRS),$(wildcard $(dir)/*.cpp))
CATALOG := $(BUILD)/compiled_extensions.h
FIELD := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard src/field/*.cpp))
APP := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard src/cell_model/*.cpp src/config/*.cpp src/config/cell/*.cpp src/config/initial/*.cpp src/output/*.cpp src/engine/*.cpp src/checkpoint/*.cpp src/extensions/*.cpp src/numerics/*.cpp) $(MODULE_SOURCES))
MAIN := $(BUILD)/src/main.o
KOKKOS_COMPONENTS := $(BUILD)/tests/cpp/components/components.o
GPU_RUNTIME := $(BUILD)/src/gpu/context.o $(BUILD)/src/gpu/$(BACKEND)/context.o \
               $(BUILD)/src/gpu/multi_gpu/device_group.o
KOKKOS_FIELD := $(BUILD)/src/simulation/field/transfer.o $(BUILD)/src/simulation/field/diffusion.o
KOKKOS_POPULATION := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard src/simulation/population/*.cpp \
    src/simulation/population/*/*.cpp src/simulation/spatial/*.cpp))
KOKKOS_ENGINE := $(KOKKOS_POPULATION) $(KOKKOS_FIELD) $(GPU_RUNTIME)
.PHONY: all gpu project_gpu clean force-toolchain-settings
all: project_gpu
gpu: project_gpu

project_gpu: $(BUILD)/project_gpu
	cp -f $< $@

$(BUILD)/project_gpu: $(MAIN) $(APP) $(FIELD) $(KOKKOS_ENGINE)
	$(GPU_LINK) $^ $(GPU_LIBS) $(YAML_LIBS) -o $@

.PHONY: python-extension
python-extension: $(BUILD)/_native.so

$(BUILD)/src/python_module.o: CPPFLAGS += $(PYTHON_CFLAGS)
$(BUILD)/_native.so: $(BUILD)/src/python_module.o $(APP) $(FIELD) $(KOKKOS_ENGINE)
	$(GPU_LINK) $(GPU_SHARED) $(LDFLAGS) $^ $(GPU_LIBS) $(YAML_LIBS) -o $@

$(BUILD)/src/config/yaml_config.o: CPPFLAGS += $(YAML_CFLAGS)
$(BUILD)/src/output/snapshot.o: CPPFLAGS += -pthread

# Make 3.81 compares timestamps at one-second resolution on macOS.
$(TOOLCHAIN_STAMP): force-toolchain-settings
	@mkdir -p $(@D)
	@set -e; \
	tmp='$@.tmp.'$$$$; \
	trap 'rm -f "$$tmp"' 0; \
	{ \
	    printf '%s %s\n%s\n' CXX "$${#STAMP_CXX}" "$$STAMP_CXX"; \
	    printf '%s %s\n%s\n' CPPFLAGS "$${#STAMP_CPPFLAGS}" "$$STAMP_CPPFLAGS"; \
	    printf '%s %s\n%s\n' CXXFLAGS "$${#STAMP_CXXFLAGS}" "$$STAMP_CXXFLAGS"; \
	    printf '%s %s\n%s\n' HOST_WARNINGS "$${#STAMP_HOST_WARNINGS}" "$$STAMP_HOST_WARNINGS"; \
	    printf '%s %s\n%s\n' NVCC "$${#STAMP_NVCC}" "$$STAMP_NVCC"; \
	    printf '%s %s\n%s\n' NVCC_FLAGS "$${#STAMP_NVCC_FLAGS}" "$$STAMP_NVCC_FLAGS"; \
	    printf '%s %s\n%s\n' LDFLAGS "$${#STAMP_LDFLAGS}" "$$STAMP_LDFLAGS"; \
	    printf '%s %s\n%s\n' CUDALIBS "$${#STAMP_CUDALIBS}" "$$STAMP_CUDALIBS"; \
	    printf '%s %s\n%s\n' YAML_CFLAGS "$${#STAMP_YAML_CFLAGS}" "$$STAMP_YAML_CFLAGS"; \
	    printf '%s %s\n%s\n' YAML_LIBS "$${#STAMP_YAML_LIBS}" "$$STAMP_YAML_LIBS"; \
	    printf '%s %s\n%s\n' PRECISION_FLAGS "$${#STAMP_PRECISION_FLAGS}" "$$STAMP_PRECISION_FLAGS"; \
	} > "$$tmp"; \
	if cmp -s "$$tmp" "$@"; then :; else \
	    if test -f "$@"; then sleep 1; touch "$$tmp"; fi; \
	    mv -f "$$tmp" "$@"; \
	fi

# Only the configuration and launch translation units see the selected model types.
EXTENSION_OBJECTS := $(BUILD)/src/extensions/registry.o $(BUILD)/src/simulation/population/setup.o \
    $(BUILD)/src/simulation/population/mechanics/advance.o $(BUILD)/src/simulation/population/phenotype/advance.o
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

$(BUILD)/%.o: %.cpp $(ENGINE_RULES) $(TOOLCHAIN_STAMP)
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

$(KOKKOS_ENGINE) $(KOKKOS_COMPONENTS): $(BUILD)/%.o: %.cpp $(ENGINE_RULES) $(TOOLCHAIN_STAMP) $(KOKKOS_CORE)
	@mkdir -p $(@D)
	$(GPU_CXX) $(GPU_WARNINGS) $(GPU_CPPFLAGS) $(CPPFLAGS) $(PRECISION_FLAGS) -Isrc -MMD -MP $(if $(filter cuda,$(BACKEND)),-x cu) -c $< -o $@

clean:
	rm -rf build project project_gpu

-include $(patsubst %.o,%.d,$(MAIN) $(APP) $(FIELD) $(KOKKOS_ENGINE))
-include $(BUILD)/src/python_module.d
