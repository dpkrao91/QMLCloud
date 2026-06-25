#!/usr/bin/env bash
# Compile the Springer Nature paper to PDF (requires a TeX Live install with
# texlive-publishers, or use the bundled sn-jnl.cls).
set -euo pipefail
cd "$(dirname "$0")/../paper"
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
echo "Built paper/main.pdf"
