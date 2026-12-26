#!/usr/bin/env bash
# Linux single-process replay only. Stage the device adapter outside the source tree.
set -eu
cd "$(dirname "$0")"/../../../..
adapter=$PWD/tests/fixtures/schema_migration/serial
prefix=$(realpath "${KOKKOS_PREFIX:?Set KOKKOS_PREFIX to a Kokkos Serial installation}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/src"
cp -R src/core "$work/src/"
ln -s "$PWD/src/generated" "$work/src/"
ln -s "$PWD/third_party" "$PWD/make" "$work/"
gpu=$work/src/core/gpu
# Reuse the host branches of the existing Kokkos atomics.
sed -i '/^#error "Select a CUDA or SYCL execution space"/c static_assert(std::is_same_v<ExecutionSpace, Kokkos::Serial>);' "$gpu/execution.h"
sed '/^template<class T>$/N; /using system_atomic/,+1d' "$gpu/sycl/atomics.h" >> "$gpu/execution.h"
cat "$adapter/memory.h" >> "$gpu/execution.h"
cp "$adapter/sort.h" "$gpu/sort.h"
cp "$adapter/context.cpp" "$gpu/sycl/context.cpp"
: > "$gpu/multi_gpu/device_group.cpp"

# Use the ordinary engine source list, with the staged single-device context.
make -C "$work" -f make/engine.mk CORE=src/core -j"${JOBS:-3}" BACKEND=sycl KOKKOS_PREFIX="$prefix" \
    GPU_CXX="g++ -std=c++20 -O0 -fPIC" CXXFLAGS="-O0 -std=c++20 -fPIC" \
    GPU_CPPFLAGS="-DPHYSICELL_KOKKOS -isystem $prefix/include" GPU_WARNINGS= "$@" project_gpu python-extension
native=$(find "$work/build/sycl" -name _native.so -print -quit)
test -f "$native"
PHYSICELL_TEST_EXTENSION="$native" PHYSICELL_GOLDEN_CLI="$work/project_gpu" \
    make -j"${JOBS:-3}" "$@" check-schema-golden
