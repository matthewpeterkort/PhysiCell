.DEFAULT_GOAL := all
CORE := src/core

include make/engine.mk
include make/tests.mk

.PHONY: generate-flatbuffers
generate-flatbuffers:
	$(PYTHON) scripts/generate_flatbuffers.py
