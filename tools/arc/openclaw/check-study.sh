#!/usr/bin/env bash
# Offline only. All integration fixtures and fake executables use temporary directories.
set -euo pipefail
cd "$(dirname "$0")"
unset ARC_OPENCLAW_BASE ARC_OPENCLAW_SANDBOX ARC_STUDY_MODE ARC_ENGINE_STARTUP_FAILURE SLURM_JOB_END_TIME
export PYTHONDONTWRITEBYTECODE=1
for entry in launch-arc-reproduction.sh openclaw-arc-browser.sh reproduction.sbatch pack-repo-backup.sh; do
  bash -n "$entry"
done
node --check arc-research/index.mjs
node --check arc-research/study.mjs
python3 test-experiments.py
python3 test-visible-work-loop.py
python3 test-study.py
if [[ $# -gt 0 ]]; then
  python3 study_replay.py "$@"
fi
