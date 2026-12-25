#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${PROTOBUF_BUILD:-"$here/../../build/protobuf"}
prefix=${PROTOBUF_PREFIX:-"$build/install"}
cmake -S "$here" -B "$build" -DPROTOBUF_PREFIX:PATH="$prefix" -DPROTOBUF_CACHE:PATH="${PROTOBUF_CACHE:-}"
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-3}"
