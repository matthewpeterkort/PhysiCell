#!/usr/bin/env bash
set -euo pipefail

# Match the compiler runtime required by the XPU wheel.
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor | tee /usr/share/keyrings/oneapi.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main' \
  | tee /etc/apt/sources.list.d/oneapi.list
apt-get update
apt-get install -y --no-install-recommends intel-oneapi-compiler-dpcpp-cpp-2026.3 intel-oneapi-libdpstd-devel
