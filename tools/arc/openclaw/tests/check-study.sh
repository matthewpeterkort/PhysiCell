#!/usr/bin/env bash
# Offline only. All integration fixtures and fake executables use temporary directories.
set -euo pipefail
cd "$(dirname "$0")/.."
unset ARC_OPENCLAW_BASE ARC_OPENCLAW_SANDBOX ARC_STUDY_MODE ARC_ENGINE_STARTUP_FAILURE SLURM_JOB_END_TIME
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/controller:$PWD/research${PYTHONPATH:+:$PYTHONPATH}"
for entry in arc-openclaw deploy/*.sh deploy/*.sbatch; do
  bash -n "$entry"
done
node --check plugin/index.mjs
node --check plugin/study.mjs
python3 tests/test-executor.py
python3 tests/test-study.py
