.DEFAULT_GOAL := all
CORE := src/core

include make/engine.mk
include make/protobuf.mk
include make/tests.mk
