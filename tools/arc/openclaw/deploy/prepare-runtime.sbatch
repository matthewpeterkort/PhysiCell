#!/usr/bin/env bash
#SBATCH --account=compbioellrott
#SBATCH --partition=batch
#SBATCH --job-name=physicell-openclaw-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077

repo=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)
recipe="$repo/tools/arc/openclaw/deploy"
root="${ARC_REPRODUCTION_MUSE_ROOT:-/home/groups/EllrottLab/$USER/arc-muse-openclaw}"
runtime="$root/runtime"
assets="$runtime/reproduction-v4"
sif="${ARC_REPRODUCTION_SIF:-$runtime/ubuntu-24.04.sif}"
[[ $(uname -sm) == "Linux x86_64" && "$root" == /* && "$sif" == /* ]]
mkdir -p "$root"/{downloads,models} "$runtime" "$(dirname "$sif")"
exec 9>"$runtime/.prepare.lock"
flock 9
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/physicell-openclaw-prepare.XXXXXXXX")
bundle=
trap 'rm -rf -- "$scratch"; if [[ -n "$bundle" ]]; then rm -rf -- "$bundle"; fi' EXIT

fetch() {
    local url=$1 dest=$2 expected=$3
    if [[ ! -f "$dest" ]]; then
        curl --fail --silent --show-error --location --retry 4 --retry-all-errors \
            --proto '=https' --continue-at - --output "$dest.partial" "$url"
        printf '%s  %s\n' "$expected" "$dest.partial" | sha256sum --check --status
        mv -- "$dest.partial" "$dest"
    else
        printf '%s  %s\n' "$expected" "$dest" | sha256sum --check --status || {
            printf 'SHA-256 mismatch for %s\n' "$dest" >&2
            return 1
        }
    fi
}

llama_release=https://github.com/ggml-org/llama.cpp/releases/download/b13527
for asset in \
    'llama-b13527-bin-ubuntu-cuda-13.5-x64 ecc8cc894defc4c038e6444f6f71dd395bfb2f65a1819a7662579d44356f8698' \
    'cudart-llama-b13527-bin-ubuntu-cuda-13.5-x64 5e130b3c04123602a53cc938dc9061712220787d287491bd23f65ffc826c6f06'; do
    read -r name sha <<< "$asset"
    fetch "$llama_release/$name.tar.gz" "$root/downloads/$name.tar.gz" "$sha"
    if [[ ! -d "$runtime/$name" ]]; then
        stage=$(mktemp -d "$runtime/.$name.XXXXXXXX")
        tar -xzf "$root/downloads/$name.tar.gz" -C "$stage" --no-same-owner
        mv -T -- "$stage" "$runtime/$name"
    fi
done
model_release=https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa
fetch "$model_release/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
    "$root/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
fetch "$model_release/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
    "$root/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2

if [[ ! -s "$sif" ]]; then
    /opt/apptainer/current/bin/apptainer pull "$scratch/ubuntu-24.04.sif" docker://ubuntu:24.04
    install -m 600 "$scratch/ubuntu-24.04.sif" "$sif.partial"
    mv -- "$sif.partial" "$sif"
fi
if [[ -d "$assets" ]]; then
    (cd "$assets" && sha256sum --check SHA256SUMS)
    printf 'Reused prepared runtime at %s\n' "$runtime"
    exit 0
fi

bundle=$(mktemp -d "$runtime/.reproduction-v4.XXXXXXXX")
install_binary() {
    local url=$1 sha=$2 exe=$3 release_dir=${1%/*} archive member
    archive="$root/downloads/${release_dir##*/}-${url##*/}"
    fetch "$url" "$archive" "$sha"
    member=$(tar -tzf "$archive" | awk -F/ -v name="$exe" '$NF == name {print}')
    [[ -n "$member" && "$member" != *$'\n'* ]]
    tar -xOzf "$archive" "$member" > "$bundle/$exe"
    chmod 700 "$bundle/$exe"
}
release=https://github.com/ai-openshell/openshell/releases/download/v0.1.10
install_binary "$release/openshell-x86_64-unknown-linux-musl.tar.gz" \
    2467a09d839bb9af43bf1d649d72e77e596578cbd8e567b6e55a0c504c222f5f openshell
install_binary "$release/openshell-gateway-x86_64-unknown-linux-gnu.tar.gz" \
    2d609a3fa586aacdd29834f66379bb6ec565549a6dc572285115d2c129d078ac openshell-gateway
install_binary https://github.com/mgoltzsche/podman-static/releases/download/v5.8.2/podman-linux-amd64.tar.gz \
    228b9adf1ba3585d1d72f0a4bb9a669de5ea806d13884b2c43b5e65601a1a580 podman

context="$scratch/context"
mkdir -p "$context/node" "$scratch/store" "$scratch/run" "$scratch/podtmp"
node=node-v24.24.0-linux-x64.tar.xz
fetch "https://nodejs.org/dist/v24.24.0/$node" "$root/downloads/$node" \
    e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17
tar -xJf "$root/downloads/$node" -C "$context/node" --strip-components=1 --no-same-owner
make_source=make-4.4.1.tar.gz
fetch "https://ftp.gnu.org/gnu/make/$make_source" "$root/downloads/$make_source" \
    dd16fb1d67bfab79a72f5e8390735c49e3e8e70b4945a15ab1f81ddb78658fb3
cp "$root/downloads/$make_source" "$context/"
compiler=$(bash "$repo/tools/codegen/install_flatc.sh")
install -m 755 "$compiler" "$context/flatc"
cp "$repo/third_party/flatbuffers/VERSION" "$context/"
podman=("$bundle/podman" --root "$scratch/store" --runroot "$scratch/run" \
    --tmpdir "$scratch/podtmp" --storage-driver vfs --cgroup-manager cgroupfs)
image=localhost/arc-physicell-openclaw:4
"${podman[@]}" build --layers=false --tag "$image" --file "$recipe/Containerfile.physicell" "$context"
"${podman[@]}" run --rm --network none --cgroups disabled --entrypoint bash "$image" -ec '
    pin=$(cat /usr/local/share/physicell-flatbuffers-version)
    [[ $(flatc --version) == "flatc version $pin" ]]
    openclaw --version | grep -F "2026.12.21"
    npm list --global --depth=0 @openclaw/searxng-plugin | grep -F "@openclaw/searxng-plugin@2026.12.21"
    make --version | grep -F "GNU Make 4.4.1"
    nvcc --version
    command -v cuda-gdb compute-sanitizer ccache
    /opt/physicell-venv/bin/python -c "import flatbuffers,numpy,yaml"
'
mkdir -p "$runtime/compat"
if [[ ! -f "$runtime/compat/libgomp.so.1" ]]; then
    "${podman[@]}" run --rm --network none --cgroups disabled --entrypoint cat "$image" \
        /usr/lib/x86_64-linux-gnu/libgomp.so.1 > "$scratch/libgomp.so.1"
    install -m 755 "$scratch/libgomp.so.1" "$runtime/compat/libgomp.so.1"
fi
"${podman[@]}" image inspect "$image" --format '{{.Id}}' > "$bundle/image.id"
"${podman[@]}" save --format docker-archive "$image" | gzip -1 > "$bundle/physicell-image.tar.gz"
(cd "$bundle" && sha256sum openshell openshell-gateway podman image.id physicell-image.tar.gz > SHA256SUMS)
mv -T -- "$bundle" "$assets"
bundle=
printf 'Prepared %s\n' "$runtime"
