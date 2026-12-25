# Host-only messages. Keep generated files outside APP and the device source lists.
ifdef PROTOBUF_PREFIX
export PROTOBUF_PREFIX
PROTOBUF_ENV := PKG_CONFIG_PATH="$(PROTOBUF_PREFIX)/lib/pkgconfig:$(PROTOBUF_PREFIX)/lib64/pkgconfig:$(PKG_CONFIG_PATH)"
endif
PROTOBUF_FLAGS := $(shell $(PROTOBUF_ENV) pkg-config --static --cflags --libs protobuf 2>/dev/null)
PROTOBUF_CFLAGS := -Isrc/generated/cpp $(filter -I% -D%,$(PROTOBUF_FLAGS))
PROTOBUF_LIBS := $(filter-out -I% -D%,$(PROTOBUF_FLAGS))
PROTOBUF_OBJECTS := $(patsubst %.cc,$(BUILD)/%.o,$(wildcard src/generated/cpp/physicell_api/*.pb.cc))
PROTOBUF_INPUTS := $(CORE)/io/input/yaml_config.cpp $(CORE)/simulation/run/run.cpp \
    $(CORE)/simulation/population/input/initial_tissue.cpp \
    $(CORE)/io/input/protobuf_config.cpp $(CORE)/simulation/cell/input/expression/translation.cpp \
    $(CORE)/simulation/intracellular/setup/expression/translation.cpp tests/cpp/test_protobuf.cpp

export STAMP_PROTOBUF_CFLAGS := $(PROTOBUF_CFLAGS)
export STAMP_PROTOBUF_LIBS := $(PROTOBUF_LIBS)
$(HOST_STAMP): STAMP_KEYS += PROTOBUF_CFLAGS
$(HOST_LINK_STAMP) $(DEVICE_LINK_STAMP): STAMP_KEYS += PROTOBUF_LIBS

PROTOBUF_CONSUMERS := $(patsubst %.cpp,$(BUILD)/%.o,$(PROTOBUF_INPUTS)) $(addprefix tidy/,$(PROTOBUF_INPUTS))
$(PROTOBUF_CONSUMERS): CPPFLAGS += $(PROTOBUF_CFLAGS)
$(filter %.o,$(PROTOBUF_CONSUMERS)): make/protobuf.mk
ifeq ($(strip $(PROTOBUF_LIBS)),)
$(PROTOBUF_CONSUMERS) $(PROTOBUF_OBJECTS): | missing-protobuf
.PHONY: missing-protobuf
missing-protobuf:
	$(error pkg-config could not resolve protobuf. Set PROTOBUF_PREFIX as described in src/proto/README.md)
endif

$(PROTOBUF_OBJECTS): $(BUILD)/%.o: %.cc make/protobuf.mk $(ENGINE_RULES) $(HOST_STAMP)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(PROTOBUF_CFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/project_gpu $(BUILD)/_native.so $(BUILD)/test_repeated_runs_gpu: $(PROTOBUF_OBJECTS)
-include $(PROTOBUF_OBJECTS:.o=.d)

.PHONY: generate-protobuf check-protobuf
generate-protobuf:
	$(PYTHON) scripts/generate_protobuf.py

check-protobuf:
	$(PYTHON) scripts/generate_protobuf.py --check
