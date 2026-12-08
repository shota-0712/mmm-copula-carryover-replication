#!/usr/bin/env bash
# (a) Rebuild results/book_mmm_input.csv from the raw CSV (no MCMC, a few seconds) and check it is byte-identical to the paper's file.
# (b) Copy the bundled intermediate files (data/intermediate/) to the paths the code reads under results/, with SHA-256 check.
source "$(dirname "$0")/_env.sh"
mkdir -p results/idinfo_stages_20261207 results/sparse
PYTHONPATH=src "$PY_LIGHT" src/book_mmm_export.py
cp data/intermediate/copula_guide_C_lag1.csv data/intermediate/copula_guide_steps.csv results/
cp data/intermediate/idinfo_stages_20261207/pairs.csv results/idinfo_stages_20261207/
cp data/intermediate/sparse/steps_full.csv results/sparse/
cd data/intermediate
if command -v sha256sum >/dev/null 2>&1; then S="sha256sum -c"; else S="shasum -a 256 -c"; fi
$S SHA256SUMS; $S SHA256SUMS.derived
