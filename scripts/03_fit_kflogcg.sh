#!/usr/bin/env bash
# Production local-level model "kflogcg" for the 65 brands (MCMC, 4 chains x 1000+1000, random_seed=1).
# Only E1's secondary arm C_A (04b) reads it: the posterior median of the carryover rate alpha (results/book_mmm_kf_kflogcg/<sid>.npz).
source "$(dirname "$0")/_env.sh"
"$PY_MMM" src/book_mmm_kf_fit.py kflogcg "$JOBS"
