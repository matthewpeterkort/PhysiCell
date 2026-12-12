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
CORE_FLAGS = $(filter-out -O%,$(CXXFLAGS)) -O2
NVCC ?= nvcc
NVCC_FLAGS ?= -O3 -std=c++17
YAML_CFLAGS ?= $(shell pkg-config --cflags yaml-0.1)
YAML_LIBS ?= $(shell pkg-config --libs yaml-0.1)
BUILD := build
BIO := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard BioFVM/*.cpp))
CORE := $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard core/*.cpp modules/*.cpp custom_modules/*.cpp))
HOST := $(BUILD)/BioFVM/BioFVM_diffusion_cpu.o
CUDA := $(BUILD)/BioFVM/BioFVM_diffusion_cuda.o
CHECKS := test_diffusion_cuda test_diffusion_cuda_integration test_gradients
CUDA_CHECKS := test_diffusion_cuda test_diffusion_cuda_integration
CUDALIBS ?= -Xcompiler=-fopenmp

.PHONY: all gpu check check-gpu check-gpu-parity bench bench-gpu clean
all: project_gpu
gpu: project_gpu

project_gpu: $(BUILD)/main.o $(CORE) $(BIO) $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ $(YAML_LIBS) -o $@

$(BUILD)/modules/PhysiCell_config.o: CPPFLAGS += $(YAML_CFLAGS)

$(CORE) $(BUILD)/BioFVM/BioFVM_mesh.o: CXXFLAGS := $(CORE_FLAGS)

$(BUILD)/%.o: %.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -I. $(CXXFLAGS) $(OMP_FLAGS) -MMD -MP -c $< -o $@

$(HOST): BioFVM/BioFVM_diffusion_cuda.cu Makefile
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -I. $(CXXFLAGS) $(OMP_FLAGS) -MMD -MP -x c++ -c $< -o $@

$(CUDA): BioFVM/BioFVM_diffusion_cuda.cu BioFVM/BioFVM_diffusion_cuda.h BioFVM/BioFVM_resident_cells.h BioFVM/BioFVM_resident_cells.inc Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -c $< -o $@

$(BUILD)/%: $(BUILD)/BioFVM/tests/%.o $(BIO) $(HOST)
	$(CXX) $(LDFLAGS) $^ $(OMP_LIBS) -o $@

$(BUILD)/%_gpu: $(BUILD)/BioFVM/tests/%.o $(BIO) $(CUDA)
	$(NVCC) $(NVCC_FLAGS) $(CUDALIBS) $^ -o $@

check: $(addprefix $(BUILD)/,$(CHECKS))
	@set -e; for test in $(addprefix $(BUILD)/,$(CHECKS)); do OMP_NUM_THREADS=1 "$$test"; done

check-gpu: project_gpu $(addprefix $(BUILD)/,$(addsuffix _gpu,$(CUDA_CHECKS)))
	@set -e; for test in $(addprefix $(BUILD)/,$(addsuffix _gpu,$(CUDA_CHECKS))); do OMP_NUM_THREADS=1 "$$test"; done
	./project_gpu
	python3 BioFVM/tests/test_resident_model.py

check-gpu-parity:
	python3 BioFVM/tests/test_resident_model.py --check-linked-reference
	$(MAKE) project_gpu
	python3 BioFVM/tests/test_resident_model.py --compare-linked

bench: $(BUILD)/bench_diffusion_cuda
	"$<" $(ARGS)

bench-gpu: $(BUILD)/bench_diffusion_cuda_gpu
	"$<" $(ARGS)

clean:
	rm -rf $(BUILD) project project_gpu

.SECONDARY: $(addprefix $(BUILD)/BioFVM/tests/,$(addsuffix .o,$(CHECKS) bench_diffusion_cuda))
-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)
