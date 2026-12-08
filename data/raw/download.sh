#!/usr/bin/env bash
# Download the raw data (Anderson 2024, figshare, Version 3, CC BY 4.0) and verify SHA-256.
# DOI: https://doi.org/10.6084/m9.figshare.25314841.v3
# The CSV (36,690,121 bytes) is not redistributed in this repository; run this script from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
fetch() {  # url  file
  if [ -f "$2" ]; then echo "exists: $2"; return; fi
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}
fetch https://ndownloader.figshare.com/files/46779652 conjura_mmm_data.csv
fetch https://ndownloader.figshare.com/files/44743624 conjura_mmm_data_dictionary.xlsx
if command -v sha256sum >/dev/null 2>&1; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
