#!/usr/bin/env bash
# E1 secondary arm C_A (65 fits; about 900 s with 4 processes). Needs 03 and 04.
source "$(dirname "$0")/_env.sh"
"$PY_MMM" src/e1_ca_run.py run --jobs "$JOBS"
"$PY_MMM" src/e1_ca_run.py summarize --e1-outdir "$(one_dir results/e1_bsens_20261207 crossing_table.csv)"
