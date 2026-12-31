# PhysiCell OpenShell image on ARC

Build inside a Slurm step using the same rootless Podman store as the OpenShell
gateway. The input checkout supplies PhysiCell's pinned compiler version and
checksum logic. The host can fetch the release, or take a verified archive as
the last argument when upstream access is unavailable.

```bash
bash ./build-physicell-image.sh /path/to/PhysiCell localhost/arc-physicell-openclaw:2
```

Use `--from localhost/arc-physicell-openclaw:2` when creating a new research
sandbox. Use the PhysiCell filesystem policy with read access to
`/opt/physicell-venv`; the default OpenShell policy cannot import packages
from that virtual environment. The build checks the C++ compiler and Python
runtime versions before tagging the image. It starts the new image with
networking disabled and checks the versions again. Existing sandboxes keep
running their current image and retain their workspaces.

The base image `localhost/arc-physicell-openclaw:1` must already be available in
the gateway's Podman store. The output image is node-local. The recipe does
not copy the research workspace, OpenClaw state, or model weights into the image.
