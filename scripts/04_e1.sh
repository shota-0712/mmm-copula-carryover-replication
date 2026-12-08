#!/usr/bin/env bash
# E1 (real data, 65 brands / 112 pairs, 445 fits). Paper: about 4,000 s with 4 processes. Resumes if interrupted.
source "$(dirname "$0")/_env.sh"
"$PY_MMM" src/e1_bsens_run.py run --jobs "$JOBS"
