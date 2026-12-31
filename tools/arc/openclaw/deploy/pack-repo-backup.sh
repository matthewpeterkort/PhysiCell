#!/usr/bin/env bash
set -euo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0

diff_patch() {
    git diff --binary --full-index --no-ext-diff --no-textconv "$@" --
}

capture_state() {
    if [[ -n $(git ls-files --unmerged) ]]; then
        echo 'Resolve unmerged Git index entries before taking a repository backup.' >&2
        exit 1
    fi
    git rev-parse HEAD
    git symbolic-ref -q HEAD || { test "$?" -eq 1 && printf '\n'; }
    git for-each-ref --format='%(objectname) %(refname)' | sha256sum
    diff_patch --cached HEAD | sha256sum
    diff_patch | sha256sum
}

case "${1:-}" in
    --state) capture_state; exit ;;
    --bundle) git bundle create - --all HEAD; exit ;;
    --staged) diff_patch --cached HEAD; exit ;;
    --unstaged) diff_patch; exit ;;
esac

: "${ARC_OPENCLAW_BASE:?}" "${ARC_OPENCLAW_SANDBOX:?}" "${SLURM_JOB_ID:?}"
[[ "$1" == --from-openshell && "$2" =~ ^[a-z0-9][a-z0-9-]{0,31}$ && "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
sandbox_exec=("$ARC_OPENCLAW_BASE/bin/openshell" -g arc sandbox exec --name "$ARC_OPENCLAW_SANDBOX"
    --no-login-shell --no-tty --workdir /sandbox/workspace --)
for ((attempt=0; attempt<6; attempt++)); do
    if timeout 8 "${sandbox_exec[@]}" openclaw gateway call sessions.list --json --params '{"includeGlobal":true}' </dev/null \
      | python3 -c 'import json,sys; sys.exit(any(s.get("hasActiveRun") is not False for s in json.load(sys.stdin)["sessions"]))'; then
        break
    fi
    sleep 5
done
destination="$HOME/.local/share/arc-reproduction/backups"
mkdir -p "$destination"
chmod 700 "$destination"
archive="$destination/$2-$SLURM_JOB_ID.tar.gz"
stage=$(mktemp -d "$destination/.pending-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

# Stream Git state to private staging on ARC home storage, which stays usable
# when the workload's NVMe is full.
stream() {
    timeout "$1" "${sandbox_exec[@]}" bash -s -- "$2" < "$0"
}

snapshot() {
    stream 15 --state > "$stage/before" &&
    stream 100 --bundle > "$stage/repository.bundle" &&
    stream 20 --staged > "$stage/staged.patch" &&
    stream 20 --unstaged > "$stage/unstaged.patch" &&
    stream 15 --state > "$stage/after" &&
    cmp "$stage/before" "$stage/after" &&
    (cd "$stage" && sha256sum < staged.patch && sha256sum < unstaged.patch) | cmp - <(tail -n 2 "$stage/before") &&
    git bundle list-heads "$stage/repository.bundle" >/dev/null &&
    sed -n '1p' "$stage/before" > "$stage/HEAD" &&
    sed -n '2p' "$stage/before" > "$stage/branch" &&
    tar -C "$stage" -czf "$stage/repository.tar.gz" repository.bundle HEAD branch staged.patch unstaged.patch &&
    tar -tzf "$stage/repository.tar.gz" >/dev/null &&
    mv -- "$stage/repository.tar.gz" "$archive"
}

for ((attempt=0; attempt<2; attempt++)); do
    if snapshot; then
        printf 'Repository backup saved to %s\n' "$archive"
        exit 0
    fi
done
echo 'Repository backup failed. See the node-local bootstrap log.' >&2
exit 1
