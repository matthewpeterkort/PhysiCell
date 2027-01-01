#!/usr/bin/env bash
#SBATCH --partition=batch
#SBATCH --job-name=physicell-openclaw-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077

repo=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)
recipe="$repo/tools/arc/openclaw/deploy"
mapfile -t storage < <(python3 -c 'import json,sys
settings = json.loads(sys.argv[1] or "{}").get("storage", {})
for key in ("runtime_root", "ubuntu_sif", "podman_path"):
    print(settings.get(key) or "")' "${1:-}")
root="${ARC_REPRODUCTION_MUSE_ROOT:-${storage[0]:-$HOME/.local/share/arc-reproduction/muse-runtime}}"
runtime="$root/runtime"
assets="$runtime/reproduction-v6"
sif="${ARC_REPRODUCTION_SIF:-${storage[1]:-$runtime/ubuntu-24.04.sif}}"
[[ $(uname -sm) == "Linux x86_64" && "$root" == /* && "$sif" == /* ]]
mkdir -p "$root"/{downloads,models} "$runtime" "$(dirname "$sif")"
exec 9>"$runtime/.prepare.lock"
flock 9
bash "$recipe/install-paper-tools.sh" "$runtime"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/physicell-openclaw-prepare.XXXXXXXX")
bundle=
cleanup() {
    local podman_bin="${bundle:-$assets}/podman"
    if [[ -d "$scratch/store" && -x "$podman_bin" ]]; then
        "$podman_bin" --root "$scratch/store" --runroot "$scratch/run" --tmpdir "$scratch/podtmp" \
            --storage-driver vfs unshare rm -rf -- "$scratch" || true
    else
        rm -rf -- "$scratch"
    fi
    if [[ -n "$bundle" ]]; then rm -rf -- "$bundle"; fi
}
trap cleanup EXIT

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

if [[ $(python3 -c 'import json,sys
openclaw = json.loads(sys.argv[1] or "{}").get("openclaw", {})
print(openclaw.get("search_provider", "tinyfish-free") == "tinyfish-free" or openclaw.get("fetch_provider") == "tinyfish")' "${1:-}") == True ]]; then
    read -r plugin_url plugin_archive plugin_sha < <(python3 "$recipe/openshell-job-config.py" tinyfish-asset)
    fetch "$plugin_url" "$root/downloads/$plugin_archive" "$plugin_sha"
fi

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

bundle=$(mktemp -d "$runtime/.reproduction-v6.XXXXXXXX")
install_binary() {
    local url=$1 sha=$2 exe=$3 release_dir=${1%/*} archive member
    archive="$root/downloads/${release_dir##*/}-${url##*/}"
    fetch "$url" "$archive" "$sha"
    member=$(tar -tzf "$archive" | awk -F/ -v name="$exe" \
        '$NF == name && (NF == 1 || (NF == 2 && $1 == ".") || $(NF-1) == "bin") {print}')
    if [[ -z "$member" || "$member" == *$'\n'* ]]; then
        printf 'Expected a single %s executable in %s\n' "$exe" "$archive" >&2
        return 1
    fi
    tar -xOzf "$archive" "$member" > "$bundle/$exe"
    chmod 700 "$bundle/$exe"
}
release=https://github.com/ai-openshell/openshell/releases/download/v0.1.15
install_binary "$release/openshell-x86_64-unknown-linux-musl.tar.gz" \
    b1b12974b9f3b63b369208f69277717999321179cb1332fdff98ee7abec6efd7 openshell
package="$root/downloads/v0.1.15-openshell_amd64.deb"
fetch https://github.com/ai-openshell/packages/releases/download/v0.1.15/openshell_amd64.deb \
    "$package" fbb4cdb058e35a6026fd0277ced6c82fa48e805f949cf7ca3d305f2131341a90
ar p "$package" data.tar.xz | tar -xJf - -C "$scratch" ./usr/bin/openshelld ./usr/lib/openshell/openshell-sandbox
install -m 700 "$scratch/usr/bin/openshelld" "$scratch/usr/lib/openshell/openshell-sandbox" "$bundle/"
# The packaged daemon includes Podman support and needs Ubuntu's newer glibc and libstdc++.
libs="$bundle/openshell-libs"
mkdir "$libs"
/opt/apptainer/current/bin/apptainer exec "$sif" tar -chf - -C /usr/lib/x86_64-linux-gnu \
    ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libgcc_s.so.1 libstdc++.so.6 | tar -xf - -C "$libs"
"$libs/ld-linux-x86-64.so.2" --library-path "$libs" "$bundle/openshelld" --version
install_binary https://github.com/NixOS/patchelf/releases/download/0.18.0/patchelf-0.18.0-x86_64.tar.gz \
    ce84f2447fb7a8679e58bc54a20dc2b01b37b5802e12c57eece772a6f14bf3f0 patchelf
# ARC's subordinate IDs come from NSS. Use a Podman build with libsubid support.
podman_source=${ARC_REPRODUCTION_PODMAN:-${storage[2]:-/usr/bin/podman}}
install -m 700 "$podman_source" "$bundle/podman"

context="$scratch/context"
mkdir -p "$context" "$scratch/store" "$scratch/run" "$scratch/podtmp"
mkdir -m 755 "$context/node"
node=node-v24.24.0-linux-x64.tar.xz
fetch "https://nodejs.org/dist/v24.24.0/$node" "$root/downloads/$node" \
    e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17
tar -xJf "$root/downloads/$node" -C "$context/node" --strip-components=1 --no-same-owner --same-permissions
make_source=make-4.4.1.tar.gz
fetch "https://ftp.gnu.org/gnu/make/$make_source" "$root/downloads/$make_source" \
    dd16fb1d67bfab79a72f5e8390735c49e3e8e70b4945a15ab1f81ddb78658fb3
cp "$root/downloads/$make_source" "$context/"
compiler=$(bash "$repo/tools/codegen/install_flatc.sh")
install -m 755 "$compiler" "$context/flatc"
cp "$repo/third_party/flatbuffers/VERSION" "$context/"
podman=("$bundle/podman" --root "$scratch/store" --runroot "$scratch/run" \
    --tmpdir "$scratch/podtmp" --storage-driver vfs --cgroup-manager cgroupfs)
"${podman[@]}" unshare awk '$1 <= 1500 && $1 + $3 > 1500 { found[FILENAME] = 1 }
    END { exit !(found[ARGV[1]] && found[ARGV[2]]) }' /proc/self/uid_map /proc/self/gid_map || {
    echo 'Rootless Podman needs ARC subordinate UID and GID mappings to build the image.' >&2
    exit 1
}
image=localhost/arc-physicell-openclaw:4
"${podman[@]}" build --layers=false --tag "$image" --file "$recipe/Containerfile.physicell" "$context"
"${podman[@]}" run --rm --network none --cgroups disabled --user 1500:1500 \
    --env HOME=/home/sandbox --entrypoint bash "$image" -ec '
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
(cd "$bundle" && sha256sum openshell openshelld openshell-sandbox openshell-libs/* patchelf podman image.id physicell-image.tar.gz > SHA256SUMS)
mv -T -- "$bundle" "$assets"
bundle=
printf 'Prepared %s\n' "$runtime"
