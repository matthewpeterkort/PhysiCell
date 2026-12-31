#!/usr/bin/env bash
# Offline only. All integration fixtures and fake executables use temporary directories.
set -euo pipefail
cd "$(dirname "$0")/.."
unset ARC_OPENCLAW_BASE ARC_OPENCLAW_SANDBOX ARC_BACKUP_AT
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/research${PYTHONPATH:+:$PYTHONPATH}"
for entry in arc-openclaw deploy/*.sh deploy/*.sbatch; do
  bash -n "$entry"
done
python3 tests/test-executor.py
