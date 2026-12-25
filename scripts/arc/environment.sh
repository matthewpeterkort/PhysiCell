#!/usr/bin/env bash
# Source from the checkout root in an ARC allocation.
if ! command -v nvcc >/dev/null; then
    module load cuda/13.0.2
fi
if ! pkg-config --exists yaml-0.1; then
    for metadata in /arc/software/*/spack/opt/spack/linux-x86_64_v3/libyaml-*/lib/pkgconfig/yaml-0.1.pc; do
        [[ -r "$metadata" ]] || continue
        libdir=$(dirname "$(dirname "$metadata")")
        export PKG_CONFIG_PATH="$libdir/pkgconfig:${PKG_CONFIG_PATH:-}"
        export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
        break
    done
fi
if ! pkg-config --exists yaml-0.1; then
    echo "libyaml development files missing. Set PKG_CONFIG_PATH to the directory containing yaml-0.1.pc." >&2
    exit 1
fi

# Slurm jobs build in private directories. Reuse a checkout on the shared
# filesystem when the compute node cannot reach GitHub.
if [[ -z ${KOKKOS_SRC:-} && -f "$PWD/build/kokkos-src/CMakeLists.txt" ]]; then
    export KOKKOS_SRC="$PWD/build/kokkos-src"
fi
if [[ -z ${PROTOBUF_PREFIX:-} && -f "$PWD/build/protobuf/install/lib/pkgconfig/protobuf.pc" ]]; then
    export PROTOBUF_PREFIX="$PWD/build/protobuf/install"
elif [[ -n ${PROTOBUF_PREFIX:-} ]]; then
    PROTOBUF_PREFIX=$(cd "$PROTOBUF_PREFIX" && pwd)
    export PROTOBUF_PREFIX
fi
