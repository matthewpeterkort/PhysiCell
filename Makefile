# Standalone PhysiCell and BioFVM checks.
.DEFAULT_GOAL := all

ifneq ($(PHYSICELL_CPP),)
CXX := $(PHYSICELL_CPP)
endif

ifeq ($(shell uname -s),Darwin)
ifeq ($(origin CXX),default)
CXX := clang++
endif
endif

CXXFLAGS ?= -O3 -march=native -std=c++20
APP_FLAGS = $(filter-out -O%,$(CXXFLAGS)) -O2
HOST_WARNINGS := -Werror=unused-function
NVCC ?= nvcc
NVCC_FLAGS ?= -O3 -std=c++17
CLANG_TIDY ?= clang-tidy
YAML_CFLAGS ?= $(shell pkg-config --cflags yaml-0.1)
YAML_LIBS ?= $(shell pkg-config --libs yaml-0.1)
BUILD := build
FIELD := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard src/microenvironment/*.cpp))
APP := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard src/cell_model/*.cpp src/config/*.cpp src/output/*.cpp src/engine/*.cpp))
MAIN := $(BUILD)/src/main.o
HOST := $(BUILD)/src/cuda/runtime_host.o
CUDA := $(BUILD)/src/cuda/runtime.o
CHECKS := test_diffusion_cuda test_diffusion_cuda_integration test_matlab
CUDA_CHECKS := test_diffusion_cuda test_diffusion_cuda_integration
TEST_OBJECTS := $(addprefix $(BUILD)/tests/,$(addsuffix .o,$(CHECKS) test_repeated_runs))
CUDA_SOURCES := $(wildcard src/cuda/*.cu src/cuda/*.h src/cuda/*.cuh src/cuda/detail/*.cuh)

.PHONY: all gpu check check-gpu check-gpu-parity tidy-unused clean
all: project_gpu
gpu: project_gpu

project_gpu: $(MAIN) $(APP) $(FIELD) $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ $(YAML_LIBS) -o $@

$(BUILD)/src/config/yaml_config.o: CPPFLAGS += $(YAML_CFLAGS)

$(APP) $(BUILD)/src/microenvironment/mesh.o: CXXFLAGS := $(APP_FLAGS)

$(BUILD)/%.o: %.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -Isrc $(CXXFLAGS) $(HOST_WARNINGS) -MMD -MP -c $< -o $@

$(HOST): $(CUDA_SOURCES) Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -Isrc $(CXXFLAGS) -MMD -MP -x c++ -c $< -o $@

$(CUDA): $(CUDA_SOURCES) Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -c $< -o $@

$(BUILD)/test_diffusion_cuda_integration $(BUILD)/test_diffusion_cuda_integration_gpu: $(BUILD)/src/microenvironment/vector.o
$(BUILD)/test_matlab: $(BUILD)/src/microenvironment/matlab.o

$(BUILD)/%: $(BUILD)/tests/%.o $(HOST)
	$(CXX) $(LDFLAGS) $^ -o $@

$(BUILD)/%_gpu: $(BUILD)/tests/%.o $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ -o $@

check: $(addprefix $(BUILD)/,$(CHECKS))
	@set -e; for test in $(addprefix $(BUILD)/,$(CHECKS)); do "$$test"; done

$(BUILD)/test_repeated_runs_gpu: $(BUILD)/tests/test_repeated_runs.o $(APP) $(FIELD) $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ $(YAML_LIBS) -o $@

check-gpu: project_gpu $(BUILD)/test_repeated_runs_gpu $(addprefix $(BUILD)/,$(addsuffix _gpu,$(CUDA_CHECKS)))
	@set -e; for test in $(addprefix $(BUILD)/,$(addsuffix _gpu,$(CUDA_CHECKS))); do "$$test"; done
	./project_gpu
	python3 tests/test_resident_model.py
	python3 tests/test_resident_model.py --compare-repeated $(BUILD)/test_repeated_runs_gpu

check-gpu-parity:
	python3 tests/test_resident_model.py --check-linked-reference
	$(MAKE) project_gpu
	python3 tests/test_resident_model.py --compare-linked

tidy-unused:
	$(CLANG_TIDY) --checks='-*,clang-diagnostic-unused-function,misc-unused-alias-decls,misc-unused-using-decls' \
	    --warnings-as-errors='*' $(patsubst $(BUILD)/%.o,%.cpp,$(MAIN) $(APP) $(FIELD) $(TEST_OBJECTS)) \
	    -- -std=c++20 -Wunused-function -Isrc $(CPPFLAGS) $(YAML_CFLAGS)

clean:
	rm -rf $(BUILD) project project_gpu

.SECONDARY: $(TEST_OBJECTS)
-include $(patsubst %.o,%.d,$(MAIN) $(APP) $(FIELD) $(HOST) $(TEST_OBJECTS))
