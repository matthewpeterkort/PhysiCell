# Standalone PhysiCell and BioFVM checks.
.DEFAULT_GOAL := all

ifneq ($(PHYSICELL_CPP),)
CXX := $(PHYSICELL_CPP)
endif

ifeq ($(shell uname -s),Darwin)
ifeq ($(origin CXX),default)
CXX := clang++
endif
OPENMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null)
OMP_FLAGS ?= -Xpreprocessor -fopenmp -I$(OPENMP_PREFIX)/include
OMP_LIBS ?= -L$(OPENMP_PREFIX)/lib -lomp
else
OMP_FLAGS ?= -fopenmp
OMP_LIBS ?= -fopenmp
endif

CXXFLAGS ?= -O3 -march=native -std=c++20
APP_FLAGS = $(filter-out -O%,$(CXXFLAGS)) -O2
NVCC ?= nvcc
NVCC_FLAGS ?= -O3 -std=c++17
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
CUDA_SOURCES := src/cuda/runtime.cu src/cuda/runtime.h src/cuda/resident_cells.h src/cuda/resident_cells.cuh
CUDALIBS ?= -Xcompiler=-fopenmp

.PHONY: all gpu check check-gpu check-gpu-parity clean
all: project_gpu
gpu: project_gpu

project_gpu: $(MAIN) $(APP) $(FIELD) $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ $(YAML_LIBS) -o $@

$(BUILD)/src/config/yaml_config.o: CPPFLAGS += $(YAML_CFLAGS)

$(APP) $(BUILD)/src/microenvironment/BioFVM_mesh.o: CXXFLAGS := $(APP_FLAGS)

$(BUILD)/%.o: %.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -Isrc $(CXXFLAGS) $(OMP_FLAGS) -MMD -MP -c $< -o $@

$(HOST): $(CUDA_SOURCES) Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -Isrc $(CXXFLAGS) $(OMP_FLAGS) -MMD -MP -x c++ -c $< -o $@

$(CUDA): $(CUDA_SOURCES) Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -c $< -o $@

$(BUILD)/test_diffusion_cuda_integration $(BUILD)/test_diffusion_cuda_integration_gpu: $(BUILD)/src/microenvironment/BioFVM_vector.o
$(BUILD)/test_matlab: $(BUILD)/src/microenvironment/BioFVM_matlab.o

$(BUILD)/%: $(BUILD)/tests/%.o $(HOST)
	$(CXX) $(LDFLAGS) $^ $(OMP_LIBS) -o $@

$(BUILD)/%_gpu: $(BUILD)/tests/%.o $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ -o $@

check: $(addprefix $(BUILD)/,$(CHECKS))
	@set -e; for test in $(addprefix $(BUILD)/,$(CHECKS)); do OMP_NUM_THREADS=1 "$$test"; done

$(BUILD)/test_repeated_runs_gpu: $(BUILD)/tests/test_repeated_runs.o $(APP) $(FIELD) $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ $(YAML_LIBS) -o $@

check-gpu: project_gpu $(BUILD)/test_repeated_runs_gpu $(addprefix $(BUILD)/,$(addsuffix _gpu,$(CUDA_CHECKS)))
	@set -e; for test in $(addprefix $(BUILD)/,$(addsuffix _gpu,$(CUDA_CHECKS))); do OMP_NUM_THREADS=1 "$$test"; done
	./project_gpu
	python3 tests/test_resident_model.py
	python3 tests/test_resident_model.py --compare-repeated $(BUILD)/test_repeated_runs_gpu

check-gpu-parity:
	python3 tests/test_resident_model.py --check-linked-reference
	$(MAKE) project_gpu
	python3 tests/test_resident_model.py --compare-linked

clean:
	rm -rf $(BUILD) project project_gpu

.SECONDARY: $(TEST_OBJECTS)
-include $(patsubst %.o,%.d,$(MAIN) $(APP) $(FIELD) $(HOST) $(TEST_OBJECTS))
