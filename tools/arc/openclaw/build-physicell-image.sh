#!/usr/bin/env bash
# Run in an ARC Slurm step with access to its node-local OpenShell gateway.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Run this build inside the ARC allocation}"
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 PHYSICELL_CHECKOUT OUTPUT_IMAGE [PINNED_FLATC_RELEASE.zip]" >&2
    exit 2
fi
checkout=$(realpath "$1")
tag=$2
recipe=$(cd "$(dirname "$0")" && pwd)/Containerfile.physicell
base="/tmp/arc-openshell-$USER-$SLURM_JOB_ID"
stage=$(mktemp -d "$base/physicell-image.XXXXXX")
trap 'rm -rf "$stage"' EXIT
podman=(podman --remote --url "unix://$base/podman.sock")
mkdir -p "$stage/tools/codegen" "$stage/third_party/flatbuffers" "$stage/archives" "$stage/context"
cp "$checkout/tools/codegen/install_flatc.sh" "$stage/tools/codegen/"
cp "$checkout/third_party/flatbuffers/VERSION" "$stage/third_party/flatbuffers/"
version=$(cat "$stage/third_party/flatbuffers/VERSION")
if [[ $# -eq 3 ]]; then
    cp "$3" "$stage/archives/flatc-$version-$(uname -s)-$(uname -m).zip"
fi
compiler=$(env -u FLATC FLATC_ARCHIVE_DIR="$stage/archives" bash "$stage/tools/codegen/install_flatc.sh")
install -m 0755 "$compiler" "$stage/context/flatc"
install -m 0644 "$stage/third_party/flatbuffers/VERSION" "$stage/context/VERSION"
cp "$recipe" "$stage/context/Containerfile"

# No downloads, GPU access, or workspace mounts in this image build or smoke check.
"${podman[@]}" build --pull=never --network=none -t "$tag" "$stage/context"
"${podman[@]}" run --rm --network=none --entrypoint /bin/sh "$tag" -ec '
    pin=$(cat /usr/local/share/physicell-flatbuffers-version)
    test "$(flatc --version)" = "flatc version $pin"
    /opt/physicell-venv/bin/python -c "import flatbuffers; assert flatbuffers.__version__ == \"$pin\""
    flatc --version
'
