# Build the PhysiCell OpenShell image

The preparation job builds [Containerfile.physicell](Containerfile.physicell)
on an ARC CPU node using rootless Podman and private temporary storage. The
recipe starts from NVIDIA CUDA 13.0.2 on Ubuntu 24.04. It installs the compiler,
debugging tools, ccache, OpenClaw, and the Python environment used by the
executor. The preparation job stages the FlatBuffers compiler pinned by the
checkout and installs the corresponding Python runtime.

Run the job from the root of the checkout.

```bash
sbatch tools/arc/openclaw/prepare-runtime.sbatch
```

The job verifies the compiler version and tool paths in a network-disabled
container, saves the image archive and ID, and writes a SHA-256 manifest.
The study job checks the manifest before opening the sandbox. The image
contains no model weights, research files, or credentials.

To build into a separate runtime, set `ARC_REPRODUCTION_MUSE_ROOT` before
submitting. Reuse that path when launching the study. An existing prepared
bundle is verified and reused.
