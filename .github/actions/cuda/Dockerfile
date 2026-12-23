FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6

RUN apt-get update && apt-get install -y --no-install-recommends \
    ccache g++ cmake git ca-certificates make libyaml-dev pkg-config python3-pytest python3-yaml python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# The host-only validator never calls the driver. Satisfy the executable's
# dynamic link dependency on a GitHub runner without an NVIDIA driver.
RUN mkdir /opt/driver-stubs && \
    ln -s /usr/local/cuda/lib64/stubs/libcuda.so /opt/driver-stubs/libcuda.so.1
ENV CUDALIBS=-L/usr/local/cuda/lib64/stubs \
    LD_LIBRARY_PATH=/opt/driver-stubs:${LD_LIBRARY_PATH} \
    CCACHE_DIR=/workspace/build/ccache \
    CCACHE_COMPILERCHECK=content \
    CCACHE_MAXSIZE=512M
WORKDIR /workspace
