# APMA: Adaptive Polyhedral Manifold Approximation

Code and LaTeX source for *"Adaptive Polyhedral Manifold Approximation for
Geometry-Preserving Synthetic Oversampling"*.

```
src/apma/            methods and manifolds
  manifolds.py       Swiss roll, helix, torus, spiral, circle, sphere, flat, bar images
                     (exact / numerically exact distance functions)
  apma.py            APMA (Algorithm 1) + flatness indicator, Eq. (5)
  generators.py      SMOTE-k, Simplex-5, PCA-MOS, DAE-MOS
  estimators.py      Levina-Bickel MLE dimension, Gavish-Donoho / Marchenko-Pastur noise level
  metrics.py         normalised off-manifold error, coverage gain
experiments/         one script per figure / table
tests/test_apma.py   18 checks against exact solutions and the proved identities
results/             raw CSV/JSON outputs, generated LaTeX table bodies (results/tables/)
paper/               main.tex, references.bib, figures/ (written by the scripts)
```

## Setup

```bash
pip install -r requirements.txt      # Python >= 3.10
```

## Commands

```bash
python -m pytest -q tests                       # 18 tests
python experiments/fig1_verification.py         # Figure 1
python experiments/fig2_fig3_illustration.py    # Figures 2, 3
python experiments/e2_fidelity.py               # Table 1, Figure 4   (~3 min, 2 cores)
python experiments/fig5_bars.py                 # Figure 5
python experiments/fig6_refinement.py           # Figure 6
python experiments/fig7_ablation.py             # Figure 7, Table 2
python experiments/e6_classification.py         # Tables 3, 4, Figure 8 (~6 min)
python experiments/table5_timing.py             # Table 5 (single thread)
cd paper && latexmk -pdf main.tex               # build the paper
```

or simply `bash run_all.sh`. `APMA_QUICK=1 bash run_all.sh` does a fast smoke run
with fewer seeds/trials. `e2_fidelity.py --plot-only` and
`e6_classification.py --analyse-only` rebuild tables/figures from the saved CSVs.

Seeds are fixed in the scripts. Each script prints the numbers quoted in the text and
writes a JSON summary to `results/`. Table bodies in the paper's format are written to
`results/tables/*.tex`.

## Paper vs. regenerated numbers

`paper/main.tex` reproduces the manuscript text, equations and tables exactly as in
the submitted PDF (numbers are typed in). The figures are included from
`paper/figures/`, which the scripts regenerate. Some details were not stated in the
manuscript, so this code fixes them as follows:

* bar-image profile `exp(-d^2 / (2 w^2))` with `w = 2.0` px in E2 (`w = 1.6 / 2.2`
  for the bars-width task),
* MLE dimension: Levina-Bickel with k = 10..20 and MacKay-Ghahramani inverse averaging,
* DAE-MOS: scikit-learn `MLPRegressor` (Adam, lr 1e-2, 300 epochs, 10 noisy copies),
* "global criterion" ablation: uncorrected residual relative to the RMS radius of the
  whole sample, tol = 0.05,
* random seeds and the embedding map Q.

So the regenerated figures and `results/tables/*.tex` match the paper's numbers in
pattern, with small differences in individual values. If you want the paper to show
your regenerated numbers, swap the hard-coded table rows in `main.tex` for
`\input{../results/tables/table1_body.tex}` (and likewise for tables 2-5).
