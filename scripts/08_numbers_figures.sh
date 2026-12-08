#!/usr/bin/env bash
# paper/numbers.tex (258 macros) and Figure 2 from the E1 / E1 C_A / E2 outputs; Figure 1 from closed-form expressions.
source "$(dirname "$0")/_env.sh"
"$PY_LIGHT" src/make_numbers_tex.py --fig2
"$PY_LIGHT" src/fig1_bias_curve.py
