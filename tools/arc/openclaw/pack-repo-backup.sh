#!/usr/bin/env bash
set -euo pipefail
umask 077

# An interactive allocation has no sbatch signal trap. Bound the existing
# controller's lifetime to the same backup window without a second scheduler.
if [[ $1 == --supervise ]]; then
    : "${ARC_OPENCLAW_BASE:?}" "${ARC_OPENCLAW_SANDBOX:?}" "${SLURM_JOB_ID:?}" "${SLURM_JOB_END_TIME:?}"
    [[ "$2" =~ ^[a-z0-9][a-z0-9-]{0,31}$ && "$SLURM_JOB_END_TIME" =~ ^[0-9]+$ ]]
    seconds=$((SLURM_JOB_END_TIME - $(date +%s) - 600))
    if (( seconds > 0 )); then
        code=0
        timeout --foreground --kill-after=15 "$seconds" python3 -u "$ARC_OPENCLAW_BASE/visible-work-loop.py" || code=$?
        # A manual stop or release of the controller must not start a backup.
        [[ $code == 124 ]] || exit "$code"
    fi
    touch "$ARC_OPENCLAW_BASE/visible-work-loop.stop"
    set -- --from-openshell "$2"
fi

if [[ $1 == --from-openshell ]]; then
    : "${ARC_OPENCLAW_BASE:?}" "${ARC_OPENCLAW_SANDBOX:?}" "${SLURM_JOB_ID:?}"
    [[ "$2" =~ ^[a-z0-9][a-z0-9-]{0,31}$ && "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]
    ctl=("$ARC_OPENCLAW_BASE/bin/openshell" -g arc)
    box=("${ctl[@]}" sandbox exec --name "$ARC_OPENCLAW_SANDBOX" --no-login-shell --no-tty --workdir /sandbox/workspace --)
    for ((attempt=0; attempt<6; attempt++)); do
        if timeout 8 "${box[@]}" openclaw gateway call sessions.list --json --params '{"includeGlobal":true}' </dev/null \
          | python3 -c 'import json,sys; sys.exit(any(s.get("hasActiveRun") is not False for s in json.load(sys.stdin)["sessions"]))'; then
            break
        fi
        sleep 5
    done
    destination="$HOME/.local/share/arc-reproduction/backups"
    mkdir -p "$destination"
    chmod 700 "$destination"
    archive="$2-$SLURM_JOB_ID.tar.gz"
    sandbox_archive="/sandbox/$archive"
    pending=$(mktemp -d "$destination/.pending-$SLURM_JOB_ID.XXXXXXXX")
    for ((attempt=0; attempt<2; attempt++)); do
        if timeout 120 "${box[@]}" bash -s -- "$sandbox_archive" < "$0" \
          && timeout 120 "${ctl[@]}" sandbox download "$ARC_OPENCLAW_SANDBOX" "$sandbox_archive" "$pending/" </dev/null \
          && tar -tzf "$pending/$archive" >/dev/null \
          && mv -- "$pending/$archive" "$destination/$archive"; then
            rmdir "$pending"
            printf 'Repository backup saved to %s/%s\n' "$destination" "$archive"
            exit 0
        fi
        rm -f -- "$pending/$archive"
    done
    rmdir "$pending"
    echo 'Repository backup failed. See the node-local bootstrap log.' >&2
    exit 1
fi

output=$1
stage=$(mktemp -d "$(dirname "$output")/repo-backup.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

capture() {
    if [[ -n $(git ls-files --unmerged) ]]; then
        echo 'Resolve unmerged Git index entries before taking a repository backup.' >&2
        exit 1
    fi
    git rev-parse HEAD > "$1/HEAD"
    git symbolic-ref -q HEAD > "$1/branch" || test "$?" -eq 1
    git for-each-ref --format='%(objectname) %(refname)' > "$1/refs"
    git diff --cached --binary --full-index --no-ext-diff --no-textconv HEAD -- > "$1/staged.patch"
    git diff --binary --full-index --no-ext-diff --no-textconv -- > "$1/unstaged.patch"
}

mkdir "$stage/before" "$stage/after"
capture "$stage/before"
git bundle create "$stage/before/repository.bundle" --all HEAD
git bundle verify "$stage/before/repository.bundle" >&2
capture "$stage/after"
for file in HEAD branch refs staged.patch unstaged.patch; do
    cmp "$stage/before/$file" "$stage/after/$file" || {
        echo "Git state changed during backup. Retry the snapshot." >&2
        exit 1
    }
done
tar -C "$stage/before" -czf "$stage/repository.tar.gz" \
    repository.bundle HEAD branch refs staged.patch unstaged.patch
mv -- "$stage/repository.tar.gz" "$output"
