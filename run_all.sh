#!/usr/bin/env bash
# Reproduce every figure and table, then build the paper.
# Quick smoke run (fewer seeds/trials):  APMA_QUICK=1 bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests
python experiments/fig1_verification.py
python experiments/fig2_fig3_illustration.py
python experiments/e2_fidelity.py            # Table 1, Figure 4
python experiments/fig5_bars.py
python experiments/fig6_refinement.py
python experiments/fig7_ablation.py          # Figure 7, Table 2
python experiments/e6_classification.py      # Table 3, Table 4, Figure 8
python experiments/table5_timing.py          # Table 5
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
