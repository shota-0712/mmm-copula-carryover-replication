#!/usr/bin/env bash
# Fast checks without production MCMC (about 10 s). Needs 02_build_data.sh first.
source "$(dirname "$0")/_env.sh"
"$PY_MMM" src/e1_bsens_run.py test
"$PY_MMM" src/e2_rho_sweep_run.py test
"$PY_LIGHT" src/check_St_example.py
"$PY_LIGHT" src/check_appendix_algebra.py | tail -1
"$PY_LIGHT" src/count_words.py | tail -1
# src/e1_ca_run.py test needs results/book_mmm_kf_kflogcg/ (03_fit_kflogcg.sh);
# src/e2_ladder_run.py test needs the E2 output (06_e2.sh). Run them after those steps:
[ -d results/book_mmm_kf_kflogcg ] && "$PY_MMM" src/e1_ca_run.py test || echo "skip e1_ca_run test (no kflogcg fits yet)"
ls -d results/e2_rho_sweep_20261207/run_*/per_fit.csv >/dev/null 2>&1 && "$PY_MMM" src/e2_ladder_run.py test || echo "skip e2_ladder_run test (no E2 output yet)"
