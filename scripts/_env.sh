# Shared settings, sourced by the numbered scripts. Run every script from any directory; it moves to the repository root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY_MMM="${PY_MMM:-python3.12}"     # environment/requirements-mmm.txt   (Python 3.12.12, PyMC 6.4.0)
PY_LIGHT="${PY_LIGHT:-python3}"    # environment/requirements-light.txt (Python 3.14.6)
JOBS="${JOBS:-4}"                  # the paper used 4 parallel processes (1 BLAS thread each)
one_dir() {  # the single run_<hash> directory under $1 that contains file $2
  local c; c=$(ls -d "$1"/run_*/ 2>/dev/null | while read -r d; do [ -f "$d/$2" ] && echo "${d%/}"; done)
  [ "$(printf '%s\n' "$c" | grep -c .)" = 1 ] || { echo "need exactly one $1/run_*/ with $2, found: $c" >&2; exit 1; }
  printf '%s\n' "$c"
}
