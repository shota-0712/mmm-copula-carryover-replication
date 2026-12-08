# Data license and attribution

## Source

Anderson, A. (2024). *Multi-Region Marketing Mix Modelling (MMM) Dataset for Several eCommerce Brands*. figshare. Dataset, Version 3.
https://doi.org/10.6084/m9.figshare.25314841.v3

License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

The original files (`conjura_mmm_data.csv`, `conjura_mmm_data_dictionary.xlsx`) are **not** included in this repository. `data/raw/download.sh` downloads them unchanged from figshare and checks their SHA-256 values (`data/raw/SHA256SUMS`).

## Our changes (derived data)

The files under `data/intermediate/` and every file the scripts write under `results/` are derived from the source data. The original data are unchanged at the source. The changes are ours, not the data provider's, and the provider does not endorse this work:

1. Rows: only the `All Territories` rows; one time series excluded (`src/common/weekly.py`, `EXCLUDE`); weeks from 2020-02-10.
2. Aggregation of the daily data to weeks (Monday-Sunday); the sales measure is net revenue (`src/common/weekly.py`).
3. Selection of 65 time series ("brands") and 5 advertising channels (paid search, shopping, Performance Max, Facebook, Instagram); a channel is used for a brand if it has spend in at least 90% of the weeks and at least 80 weeks (`src/phase5_m3_multi.py`, `ok_media`); the first 9 weeks of each series are dropped (`src/book_mmm_export.py`).
4. Constructed variables: Black Friday and Christmas week indicators, an approximate currency factor (`src/common/fx.py`), copula correction terms and the selection tables of correction terms (`data/intermediate/`).

Derived data in this repository are shared under the same license (CC BY 4.0), with attribution to the source above.
