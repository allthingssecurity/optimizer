# Weighted-Muon paper

arXiv preprint: *Weighted-Muon: Orthogonalized Optimization in a Gradient Row/Column RMS Metric.*

## Build

```bash
./build.sh            # regenerate figures + compile PDF
# or manually:
.venv/bin/python figs/make_figs.py
tectonic weighted_muon.tex
```

## Layout

| File | Role |
|------|------|
| `weighted_muon.tex` | paper source (single file, embedded bibliography) |
| `weighted_muon.pdf` | compiled preprint |
| `data/results.json` | all numeric results the figures read from |
| `figs/make_figs.py` | figure generator (produces the 5 PDFs) |
| `figs/*.pdf` | vector figures |

## Result numbers and the scripts that produced them

The paper reports results from the experiment scripts in the parent directory:

- `wm_bench.py` — matched nanoGPT table + graft ablation (3 seeds)
- `satr_ablate.py`, `satr_ablate2.py` — exponent sweep (2 seeds)
- `smollm_ft.py` — SmolLM2-135M fine-tune
- `mnist_wm.py` — MNIST MLP matched comparison (3 seeds)
- `weighted_muon.py` — the optimizer itself

## arXiv submission

Upload `weighted_muon.tex` plus the `figs/*.pdf` files. arXiv runs its own
LaTeX; the source uses only standard packages (amsmath, graphicx, booktabs,
natbib, algorithm, algorithmic, subcaption, hyperref). No external `.bib`:
the bibliography is inline via `thebibliography`.

## Citations to confirm before submission

The NorMuon and Column-Normalized Adam (Conda) lines of work are referenced in
prose (Section 2 and Discussion) without a formal citation because exact
author/year were not verified. Add proper references before posting.
