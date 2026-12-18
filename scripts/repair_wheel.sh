#!/usr/bin/env bash
# Run in a wheel build environment with auditwheel, patchelf and wheel.
set -eu

case "${PHYSICELL_BACKEND:?Choose cuda or xpu}" in
    cuda)
        # The NVIDIA driver supplies this library on the target host.
        auditwheel repair --plat manylinux_2_39_x86_64 --exclude libcuda.so.1 dist/physicell_cuda-*.whl
        ;;
    xpu)
        # intel-sycl-rt installs these libraries and the device loader together.
        tmp=$(mktemp -d)
        trap 'rm -rf "$tmp"' EXIT
        auditwheel repair --plat manylinux_2_39_x86_64 --wheel-dir "$tmp" \
            --exclude libsycl.so.9 --exclude libsvml.so --exclude libirng.so \
            --exclude libimf.so --exclude libintlc.so.5 dist/physicell_xpu-*.whl
        wheel unpack -d "$tmp" "$tmp"/*.whl
        # Intel wheel data lands in lib/ for a venv and lib/pythonX.Y/ for --user.
        patchelf --add-rpath '$ORIGIN/../../..:$ORIGIN/../..' "$tmp"/physicell_xpu-*/physicell_xpu/_native*.so
        mkdir -p wheelhouse
        wheel pack -d wheelhouse "$tmp"/physicell_xpu-*/
        ;;
    *)
        echo "Unknown backend: $PHYSICELL_BACKEND" >&2
        exit 1
        ;;
esac
