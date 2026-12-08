#!/usr/bin/env bash
# E2 (simulation, 22 arms x 200 repetitions = 4,400 fits). Paper: 33,828 s with 4 processes. Resumes if interrupted.
source "$(dirname "$0")/_env.sh"
"$PY_MMM" src/e2_rho_sweep_run.py run --jobs "$JOBS"
