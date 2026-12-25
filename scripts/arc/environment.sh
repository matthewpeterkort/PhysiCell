#!/usr/bin/env bash
# Source from the checkout root in an ARC allocation.
if ! command -v nvcc >/dev/null; then
    module load cuda/13.0.2
fi
if ! command -v pkg-config >/dev/null || ! pkg-config --exists yaml-0.1; then
    for prefix in /arc/software/*/spack/opt/spack/linux-x86_64_v3/libyaml-*; do
        [[ -r "$prefix/include/yaml.h" ]] || continue
        export YAML_CFLAGS="${YAML_CFLAGS:--I$prefix/include}"
        export YAML_LIBS="${YAML_LIBS:--L$prefix/lib -lyaml}"
        export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
        break
    done
fi

# Slurm jobs build in private directories. Reuse a checkout on the shared
# filesystem when the compute node cannot reach GitHub.
if [[ -z ${KOKKOS_SRC:-} && -f "$PWD/build/kokkos-src/CMakeLists.txt" ]]; then
    export KOKKOS_SRC="$PWD/build/kokkos-src"
fi
