#!/usr/bin/env bash
# Print the selected compiler path on stdout. Keep build logs on stderr.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
version=$(cat "$root/third_party/flatbuffers/VERSION")
target="$root/build/flatbuffers/bin/flatc"
archives="${FLATC_ARCHIVE_DIR:-$root/build/flatbuffers/archives}"

matches() {
    [[ $("$1" --version 2>/dev/null) == "flatc version $version" ]]
}

if [[ -n ${FLATC:-} ]]; then
    matches "$FLATC" || { echo "Expected flatc $version at $FLATC" >&2; exit 1; }
    echo "$FLATC"
    exit 0
fi
for compiler in "$target" "$(command -v flatc || true)"; do
    if [[ -x $compiler ]] && matches "$compiler"; then
        echo "$compiler"
        exit 0
    fi
done

# https://github.com/google/flatbuffers/releases/expanded_assets/v26.12.11
[[ $version == 26.12.11 ]] || { echo "Update flatc checksums for $version" >&2; exit 1; }
source_sha=e08a67d118193cde575ad720f8c153984cfa2309971343cf7196612e689cb301
asset=
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)
        asset=Linux.flatc.binary.g%2B%2B-13.zip
        sha=97dc397fd2ea57241a2419030299b66dc880ba0016abe6070dce3754b6ac44f9 ;;
    Darwin-arm64)
        asset=Mac.flatc.binary.zip
        sha=ab257bb0afb60c92548e725a3a70f7005bc78aff64d3e94f6687a0b10370b61c ;;
    Darwin-x86_64)
        asset=MacIntel.flatc.binary.zip
        sha=eb4f53846be6984b22dbf20c1c27c39310ab6f1c0b7313843842d65cfeac29ab ;;
esac

mkdir -p "$(dirname "$target")"
tmp=$(mktemp -d "$target.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
fetch() {
    local cached="$archives/$3"
    if [[ -f $cached ]]; then
        cp "$cached" "$tmp/archive" || return 1
    else
        curl --retry 2 -fsSL "$1" -o "$tmp/archive" || return 1
    fi
    if command -v sha256sum >/dev/null; then
        echo "$2  $tmp/archive" | sha256sum -c - >&2
    else
        echo "$2  $tmp/archive" | shasum -a 256 -c - >&2
    fi
}

prebuilt() {
    [[ -n $asset ]] &&
        fetch "https://github.com/google/flatbuffers/releases/download/v$version/$asset" "$sha" flatc-$version-$(uname -s)-$(uname -m).zip &&
        unzip -p "$tmp/archive" flatc > "$tmp/flatc" &&
        chmod +x "$tmp/flatc" && matches "$tmp/flatc"
}

if ! prebuilt; then
    echo "Building flatc $version from source" >&2
    fetch "https://codeload.github.com/google/flatbuffers/tar.gz/refs/tags/v$version" "$source_sha" flatbuffers-$version.tar.gz || {
        echo "Provide a verified FlatBuffers archive in $archives or set FLATC to the pinned compiler ($version)." >&2
        exit 1
    }
    tar -xzf "$tmp/archive" -C "$tmp"
    generator=()
    if command -v ninja >/dev/null; then generator=(-G Ninja); fi
    cmake "${generator[@]}" -S "$tmp/flatbuffers-$version" -B "$tmp/build" -DCMAKE_BUILD_TYPE=Release \
        -DFLATBUFFERS_BUILD_TESTS=OFF -DFLATBUFFERS_BUILD_FLATLIB=OFF -DFLATBUFFERS_BUILD_GRPCTEST=OFF >&2
    cmake --build "$tmp/build" --target flatc --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" >&2
    mv "$tmp/build/flatc" "$tmp/flatc"
    matches "$tmp/flatc" || { echo "Built flatc version mismatch" >&2; exit 1; }
fi
mv "$tmp/flatc" "$target"
echo "$target"
