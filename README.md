# Replication package for "Validity Conditions for Gaussian Copula Endogeneity Correction in Marketing Mix Models: Adstock-Induced Bias"

Shota Horie (Graduate School of Management, Tokyo University of Science). Manuscript prepared for *Marketing Letters*.

The structure of this README follows the template of the AEA Data Editor (Social Science Data Editors, 2022).

## Overview

The code in this package reproduces every number, table and figure of the empirical and simulation parts of the paper:

- **E1** (real data, Section 4): the specification sensitivity of the marginal return (mROAS) to the lag coefficient `b` of the copula correction term, for 112 brand-channel pairs of 65 e-commerce brands (445 Bayesian fits; the 390 fits of the five terms and the uncorrected model enter the paper, and the other 55 are a preregistered secondary run on the 23 selected pairs), plus its preregistered secondary arm `C_A` (65 fits).
- **E2** (simulation, Section 3): 22 arms x 200 repetitions = 4,400 Bayesian fits of the production model on simulated data with confounder persistence `rho`.
- **E2L** (additional preregistered ladder experiment that reuses E2; see "Status" below).
- `paper/numbers.tex` (258 LaTeX macros used in the text and tables), Figure 1 (closed-form bias curve) and Figure 2 (E1 ranges).

The raw data are public (figshare, CC BY 4.0) and are downloaded by a script. One small derived input is rebuilt from the raw data; four small intermediate files are bundled (see "Dataset list"). A full run takes about 11-12 hours on one Apple-silicon laptop with 4 parallel processes, almost all of it in E2.

**Status (2026-12-08).** The E2L runner (`src/e2_ladder_run.py`) is final as preregistered (v1.2); the run was started after its last pre-results commit, and its results are not yet in the paper. This package will be updated when they are.

## Data Availability and Provenance Statements

### Statement about rights

- [x] I certify that the author of the manuscript has legitimate access to and permission to use the data used in this manuscript.
- [x] I certify that the author of the manuscript has documented permission to redistribute/publish the data contained within this replication package (CC BY 4.0, see `DATA_LICENSE.md`).

### Summary of availability

- [x] All data **are** publicly available.

### Details on each data source

| Data source | Files | Provided | Access |
|---|---|---|---|
| Anderson, A. (2024). *Multi-Region Marketing Mix Modelling (MMM) Dataset for Several eCommerce Brands*. figshare, Version 3. https://doi.org/10.6084/m9.figshare.25314841.v3 | `conjura_mmm_data.csv` (36,690,121 bytes), `conjura_mmm_data_dictionary.xlsx` | No (downloaded by `data/raw/download.sh`) | Public, CC BY 4.0 |

`data/raw/download.sh` downloads both files from `https://ndownloader.figshare.com/files/46779652` and `https://ndownloader.figshare.com/files/44743624` and checks them against `data/raw/SHA256SUMS` (the MD5 values also match the ones figshare reports). The raw file is not redistributed here only because of its size. Our modifications are listed in `DATA_LICENSE.md`.

## Dataset list

Inputs that the analysis code reads. All paths under `results/` are created by the scripts; `results/` is not part of the repository.

| File read by the code | Source | How it is provided | Produced by | Read by |
|---|---|---|---|---|
| `data/raw/conjura_mmm_data.csv` | figshare (above) | downloaded, SHA-256 checked | `data/raw/download.sh` | `src/book_mmm_export.py` (via `src/common/weekly.py`) |
| `results/book_mmm_input.csv` (65 brands, 8,671 brand-weeks) | derived | **(a) rebuilt from raw** in a few seconds; byte-identical to the file used in the paper (SHA-256 in `data/intermediate/SHA256SUMS.derived`) | `src/book_mmm_export.py` (+ `phase5_m3_multi.py`, `phase5_m3_spec.py`, `phase5_m3_fit.py`, `common/`, `mmm/`) | all E1 scripts, `book_mmm_kf_fit.py` |
| `results/sparse/steps_full.csv` (13 KB) | derived | **(b) bundled** as `data/intermediate/sparse/steps_full.csv` | `sparse_copula_keep.py full` in the research repository, from two full MCMC fits of all 65 brands (`kflogcallfull`, `kflog`) | E1 (`keep` column: the 23 correction terms of the production model; the secondary `keep_*` specifications), `book_mmm_kf_fit.py kflogcg` |
| `results/idinfo_stages_20261207/pairs.csv` (89 KB) | derived | **(b) bundled** | `idinfo_stages.py` in the research repository, from the `kflogcg` fit | E1 (only the `zero_frac` column, as a consistency check of the share of zero-spend weeks) |
| `results/copula_guide_C_lag1.csv` (749 KB) | derived | **(b) bundled** | `copula_C_lag.py` in the research repository (it also compares with an older file, so it is not runnable on its own) | `book_mmm_kf_fit.py kflogcg` (the 23 production correction terms) |
| `results/copula_guide_steps.csv` (26 KB) | derived | **(b) bundled** | `copula_guide_steps.py` in the research repository, from earlier MCMC fits (`book_mmm_cop1`, `book_mmm_basefit`) | `breakeven_T.py`, `semisynth_compare.py` (imported, but these functions are not called by E1/E2) |
| `results/book_mmm_kf_kflogcg/<sid>.npz` (65 files, 21 MB) | derived | **(a) rebuilt by MCMC** (`scripts/03_fit_kflogcg.sh`) | `src/book_mmm_kf_fit.py kflogcg` | `src/e1_ca_run.py` (posterior median of the carryover rate alpha), `e1_ca_run.py test` |
| `results/e2_rho_sweep_20261207/run_<hash>/` | E2 output | (a) rebuilt (`scripts/06_e2.sh`) | `src/e2_rho_sweep_run.py` | `src/e2_ladder_run.py` (via `E2_SOURCE_DIR`) |

The four bundled files (b) come from the research repository at the commits below; their SHA-256 values are in `data/intermediate/SHA256SUMS` and are checked by `scripts/02_build_data.sh`. Their producers depend on chains of exploratory MCMC fits that are not part of the paper, so we ship the files instead of the chains. None of them contains sales-derived estimates that E1 or E2 report; they fix which 23 correction terms the production model `kflogcg` contains, plus a sanity check.

| Bundled file | Last commit in the research repository |
|---|---|
| `copula_guide_C_lag1.csv` | `ceecda0` (2026-12-01) |
| `copula_guide_steps.csv` | `40ebea2` (2026-12-02) |
| `sparse/steps_full.csv` | `3989522` (2026-12-02) |
| `idinfo_stages_20261207/pairs.csv` | `ab741f6` (2026-12-06) |

## Computational requirements

### Software requirements

Two Python environments were used (pinned versions in `environment/`):

- **MCMC environment** (`environment/requirements-mmm.txt`): Python 3.12.12, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, PyMC 6.4.0, PyTensor 3.3.8, ArviZ 1.3.0, xarray 2026.9.0, numba 0.68.0, PyYAML 6.0.4. Full list: `environment/freeze-mmm15.txt`.
- **Light environment** (`environment/requirements-light.txt`): Python 3.14.6, numpy 2.5.2, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.1, sympy 1.14.0, jax 0.12.0.1, numpyro 0.22.0, PyYAML 6.0.4. Used for the data build (`book_mmm_export.py` imports numpyro/jax at module level but runs no MCMC), `numbers.tex`, both figures and the checks. Full list: `environment/freeze-light.txt`.
- `bash`, `curl`, `make`, and `sha256sum` or `shasum`. A LaTeX distribution with `elsarticle` to compile the paper (pdfLaTeX).

```
python3.12 -m venv .venv_mmm   && .venv_mmm/bin/pip install -r environment/requirements-mmm.txt
python3.14 -m venv .venv_light && .venv_light/bin/pip install -r environment/requirements-light.txt
```

### Controlled randomness

All random numbers are seeded. The MCMC runners also write, for every fit, a key that hashes the data arrays, the correction term and the seeds, and refuse to reuse an output whose key differs.

| Where | File : line | Value |
|---|---|---|
| E1 sampler seed, retry seed | `configs/e1_e2_prereg_20261207.yaml` : 44-45 | `seed: 1`, `retry_seed: 2` |
| E1 C_A sampler seed, retry seed | `configs/e1_e2_ca_addendum_20261207.yaml` : 28-29 | `seed: 1`, `retry_seed: 2` |
| E2 data-generating process (repetition `r`) | `configs/e1_e2_prereg_20261207.yaml` : 72; used in `src/e2_rho_sweep_run.py` : 61 | `SeedSequence([20261217, r])` |
| E2 sampler seed, retry seed | `configs/e1_e2_prereg_20261207.yaml` : 73-74 | `10000 + r`, `20000 + r` |
| E2 bootstrap | `configs/e1_e2_prereg_20261207.yaml` : 82; `src/e2_rho_sweep_run.py` : 318 | `20261219 + i` |
| E2 C_A bootstrap | `configs/e1_e2_ca_addendum_20261207.yaml` : 19; `src/e2_rho_sweep_run.py` : 374 | `20261229 + k` |
| E2L sampler seeds | `src/e2_ladder_run.py` : 242 | M1: `10000 + r` / `20000 + r` (same as E2); other MCMC stages: `30000 + r` / `40000 + r` |
| E2L bootstrap (quantity `i`) | `src/e2_ladder_run.py` : 327 | `default_rng(20261222 + i)`, 20,000 resamples |
| Production fit `kflogcg` | `src/book_mmm_kf_fit.py` : 139 | `pm.sample(..., random_seed=1)`, 4 chains, `cores=1` |
| Sampler settings for E1/E2 | `src/e1e2_common.py` : 144-151 (`sampler_for`) | from the config files |
| Monte Carlo check of the S_t example | `src/check_St_example.py` : 5 | `default_rng(1)` |
| Numerical checks of the appendix algebra | `src/check_appendix_algebra.py` : 81 | `default_rng(20261207)` |
| Figure 1, `numbers.tex`, Figure 2 | `src/fig1_bias_curve.py`, `src/make_numbers_tex.py` | deterministic |

With the same library versions and hardware, the posterior draws are identical. Different versions or CPU architectures can change the draws (and therefore the last digits of the numbers). The output directory name `run_<hash>` includes a hash of the config, the code files, the input files and the library versions, so it differs from the hashes cited in `paper/numbers.tex` (for example `run_664b12f3e8b4`): two code files were changed in their paths (see the end of this README).

### Memory, runtime, storage requirements

All runs of the paper were done on one Apple MacBook (Apple M5, 10 cores, 24 GB memory, macOS 27.2), 4 parallel processes with 1 BLAS thread each.

| Step | Fits | Wall time in the paper's run |
|---|---|---|
| `01`-`02` data | none | under 1 minute (plus download) |
| `03` `kflogcg` production fit | 65 | not recorded (the fits were produced on 2026-12-02; the 65 files were written within a few minutes) |
| `04` E1 | 445 | 3,992 s (from `diag_blocks.jsonl` of the paper's run) |
| `05` E1 C_A | 65 | about 900 s (first to last fit 20:29:46-20:44:41) |
| `06` E2 | 4,400 | 33,828 s (`diag_blocks.jsonl`) |
| `07` E2L | non-MCMC stages (O1-O4) + new MCMC cells x 200 repetitions (see the preregistration) | not yet measured |
| `08`-`09` numbers, figures | none | seconds |

The runners stop if free disk space falls below 3 GB. The numba cache is written to `$TMPDIR/e1e2_numba_cache` (set `E1E2_NUMBA_CACHE_DIR` to change it); without a separate cache it grew to 14 GB once.

## Description of programs/code

| Path | Purpose |
|---|---|
| `src/book_mmm_export.py` | Builds `results/book_mmm_input.csv` from the raw data (weekly aggregation, 65 brands, 5 channels, holiday dummies). Uses `src/phase5_m3_multi.py`, `src/phase5_m3_spec.py`, `src/phase5_m3_fit.py`, `src/common/{weekly,fx,baseline}.py`, `src/mmm/model.py` (+ `configs/priors_mmm.yaml`, read at import). |
| `src/book_mmm_kf_fit.py` | Production local-level (Kalman) model `kflogcg` (`configs/base_improve.yaml`). Imports `src/book_mmm_dyn_fit.py`; `src/common/sparse.py` only for masked variants. |
| `src/e1_bsens_run.py` | E1 runner (`test` / `smoke` / `run` / `summarize`). |
| `src/e1_ca_run.py` | E1 secondary arm C_A. |
| `src/e2_rho_sweep_run.py` | E2 runner. |
| `src/e2_ladder_run.py` | E2L runner (work in progress, see Status). |
| `src/e1e2_common.py` | Shared parts: thread pinning, run hash, resumable atomic outputs, retry rule. |
| `src/mcmc_posctrl.py` | `fit_k2`: the copy of the production model used by E1/E2. Imports `breakeven_T.py`, `semisynth_compare.py`, `book_mmm_dyn_fit.py`, `book_mmm_kf_fit.py`. |
| `src/make_numbers_tex.py` | Writes `paper/numbers.tex` and Figure 2 from the E1/E1 C_A/E2 outputs. |
| `src/fig1_bias_curve.py` | Figure 1 from the closed-form expressions of Proposition 1; also prints and checks the appendix table values. |
| `src/check_St_example.py` | Monte Carlo check of the worked example of the correction terms. |
| `src/check_appendix_algebra.py` | Symbolic and numeric checks of the appendix identities (56 items). |
| `src/count_words.py` | Word count of the manuscript. |
| `configs/` | Preregistered settings of E1/E2 (`e1_e2_prereg_20261207.yaml`, `e1_e2_ca_addendum_20261207.yaml`) and model priors (`base_improve.yaml`, `priors_mmm.yaml`). The code reads `configs/`, so the folder keeps that name. |
| `preregistration/` | Preregistration documents and their commit hashes (`preregistration/README.md`). |
| `paper/` | LaTeX source of the manuscript and the online appendix, `numbers.tex`, figures. |
| `scripts/` | Numbered shell scripts; `Makefile` calls them. |

Code comments are partly in Japanese. Comments that cite internal documents (for example `docs/design/...`, `docs/reports/...`, claim IDs) refer to the author's research repository, which is not public; the preregistration documents cited there are in `preregistration/`.

### License for code

MIT (`LICENSE`). Data: CC BY 4.0 (`DATA_LICENSE.md`).

## Instructions to replicators

Run everything from the repository root.

```
make data   PY_LIGHT=.venv_light/bin/python                  # download (37 MB), rebuild book_mmm_input.csv, stage intermediates, checksums
make test   PY_MMM=.venv_mmm/bin/python PY_LIGHT=.venv_light/bin/python   # about 10 s, no production MCMC
make all    PY_MMM=.venv_mmm/bin/python PY_LIGHT=.venv_light/bin/python   # everything below, about 11-12 h
```

or step by step: `scripts/01_download_data.sh` ... `scripts/09_wordcount.sh` (same variables `PY_MMM`, `PY_LIGHT`, `JOBS`). The MCMC runners resume after an interruption with the same command. Short-chain checks: `python src/e1_bsens_run.py smoke --jobs 4`, `python src/e2_rho_sweep_run.py smoke --jobs 4` (outputs in `results/*_smoke/`; `python src/make_numbers_tex.py --test` reads them).

`make numbers` overwrites `paper/numbers.tex` and `paper/figures/fig2_e1_ranges.pdf`. Compare with `git diff paper/numbers.tex`: only the second line (the run directories) should change. It requires exactly one `run_*` directory per experiment under `results/`; otherwise pass `--e1-dir`, `--e2-dir`, `--ca-dir`.

## List of tables, figures and numbers

| Exhibit | Location in paper | Program | Output read | Macros in `numbers.tex` |
|---|---|---|---|---|
| Figure 1 (relative asymptotic bias) | Sec. 2, `fig:bias_curve` | `src/fig1_bias_curve.py` | none (closed form) | none; writes `paper/figures/fig1_bias_curve.{pdf,png}` |
| Table 1 (preregistered predictions, E2) | Sec. 3, `tab:e2` | `src/e2_rho_sweep_run.py` -> `src/make_numbers_tex.py` (`e2_macros`) | `judgement.csv`, `judgement_overall.json` | `Etwo{Verdict,N,Est,CI,PosLo,Cell}{A..F}`, `EtwoOverall*`, `EtwoSignReversal`, `EtwoNfits`, `EtwoNconv`, `EtwoTrueZR` |
| E2 secondary numbers (text, online appendix) | Sec. 3, OA | same (`e2_macros`, `e2_posthoc_macros`) | `main_by_rho.csv`, `secondary_by_cell.csv`, `ca_secondary_by_rho.csv`, `fits/*.json` | `EtwoErr*`, `EtwoSD*`, `EtwoNcom*`, `EtwoRpt*`, `EtwoCAR*`, `EtwoPH*`, `Etwo{Err,SD,N}Ref` |
| Figure 2 (E1 ranges of mROAS) | Sec. 4, `fig:e1` | `src/e1_bsens_run.py` -> `src/make_numbers_tex.py --fig2` | `pair_table.csv` | none; writes `paper/figures/fig2_e1_ranges.pdf` |
| Table 2 (pairs whose range contains the break-even mROAS) | Sec. 4, `tab:e1` | `src/e1_bsens_run.py` -> `src/make_numbers_tex.py` (`e1_macros`) | `crossing_table.csv` | `Eone{Cross,Eval,Uneval,Contact,Bounds,Cell}{All,ZF,Six,Keep}{Gtwo..Gten}` |
| E1 text numbers | Sec. 4, abstract | same (`e1_macros`) | `width_summary.csv`, `diff_80_vs_112.csv`, `convergence_by_spec.csv` | `EoneN*`, `EoneW*`, `EoneMedWdiff` |
| E1 secondary arm C_A | Sec. 4, OA | `src/e1_ca_run.py` -> `make_numbers_tex.py` (`ca_macros`) | `ca_six_spec_crossing.csv`, `ca_vs_grid_pairs.csv` | `EoneCA*` |
| E1 post-hoc descriptions (labelled as not preregistered in the paper) | Sec. 4, OA | `make_numbers_tex.py` (`posthoc_macros`) | `pair_table.csv` (E1), `ca_vs_grid_pairs.csv` | `EonePH*` |
| Word count | - | `src/count_words.py` | `paper/sections/*.tex`, `paper/refs.bib` | - |

A short-chain smoke run of E2 in this package (`src/e2_rho_sweep_run.py smoke`, 22 fits) gave posterior summaries identical (difference 0.0) to the smoke runs in the research repository.

`paper/numbers.tex` defines 258 macros (159 `Eone*`, 99 `Etwo*`). Running `src/make_numbers_tex.py` on the paper's E1, E1 C_A and E2 outputs reproduced all 258 macro values exactly (only the source line differs). Figure 1 (PNG) was byte-identical when regenerated; the PDFs of Figures 1 and 2 differed only in the embedded creation date.

**Numbers not produced by this package.** Some sentences of the online appendix and of the discussion report earlier exploratory or diagnostic analyses of the research project (for example the quasi-differencing comparison, the positive-control MCMC study, the identification-information diagnostic and the large-sample check of the local-level case). Their code is in the research repository and is not part of this package; the LaTeX comments next to those sentences name the internal source.

## References

- Anderson, A. (2024). Multi-Region Marketing Mix Modelling (MMM) Dataset for Several eCommerce Brands. figshare. Dataset, Version 3. https://doi.org/10.6084/m9.figshare.25314841.v3
- Social Science Data Editors (2022). A template README for social science replication packages (v1.1). https://social-science-data-editors.github.io/template_README/

## Changes made for this package (paths only)

The code was copied from the author's research repository. **No computation was changed. Only file paths were changed, in two files** (each marked by a comment at the top of the file and `# [replication] path only` on the line):

| File | Change |
|---|---|
| `src/e1e2_common.py` | Default numba cache directory: a machine-specific absolute temporary path -> `$TMPDIR/e1e2_numba_cache` (override with `E1E2_NUMBA_CACHE_DIR`). |
| `src/e2_ladder_run.py` | `SOURCE` (the E2 run directory, originally the fixed `results/e2_rho_sweep_20261207/run_664b12f3e8b4`) -> `$E2_SOURCE_DIR`, else the one `run_*` directory under `results/e2_rho_sweep_20261207/` with `per_fit.csv`. `PREREG` -> `preregistration/e2_ladder_prereg_20261208.md`. |

All other files are identical to the research repository except for code comments and the preregistration documents, where the names of individual reviewers and assistants were replaced by role labels (`src/e2_ladder_run.py`: the version of commit `54d90d0`, 2026-12-08, the last commit before its results). Comment-only changes do not affect any computation. `paper/` and `src/make_numbers_tex.py` are the versions of commit `318a80e` (2026-12-08 16:43); `paper/ja/` (Japanese translation) is not included. The four bundled intermediate files are unchanged copies. Because `src/e1e2_common.py` enters the run hash, output directory names differ from those in the paper.
