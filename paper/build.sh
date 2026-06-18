#!/usr/bin/env bash
# Build the Weighted-Muon paper. Regenerates figures then compiles the PDF.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/Users/I074560/projects/experiments/optimizer/.venv/bin/python

echo "[1/2] regenerating figures"
"$PY" "$HERE/figs/make_figs.py"

echo "[2/2] compiling weighted_muon.tex"
tectonic "$HERE/weighted_muon.tex"

echo "done -> $HERE/weighted_muon.pdf"
