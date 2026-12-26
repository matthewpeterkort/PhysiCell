.DEFAULT_GOAL := all
CORE := src/core

include make/engine.mk
include make/tests.mk

LOCAL_FLATC := build/flatbuffers/bin/flatc

.PHONY: install-flatc flatbuffers regen-flatbuffers generate-flatbuffers
install-flatc:
	tools/codegen/install_flatc.sh

flatbuffers regen-flatbuffers generate-flatbuffers:
	@compiler=$$(tools/codegen/install_flatc.sh) && FLATC="$$compiler" $(PYTHON) tools/codegen/generate_flatbuffers.py
