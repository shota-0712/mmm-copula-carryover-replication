#!/usr/bin/env bash
# E2L (additional ladder experiment; preregistration/e2_ladder_prereg_20261208.md). Reuses the E2 output of 06.
source "$(dirname "$0")/_env.sh"
export E2_SOURCE_DIR="${E2_SOURCE_DIR:-$PWD/$(one_dir results/e2_rho_sweep_20261207 per_fit.csv)}"
"$PY_MMM" src/e2_ladder_run.py run --jobs "$JOBS"
