Generate 5 publication-quality figures for an arXiv machine-learning paper on the "Weighted-Muon" optimizer.

HARD REQUIREMENTS
- Use exactly this Python interpreter (it has numpy + matplotlib 3.11): /Users/I074560/projects/experiments/optimizer/.venv/bin/python
- Read all numeric data from: /Users/I074560/projects/experiments/optimizer/paper/data/results.json  (do NOT hardcode numbers; load them)
- Write all output PDFs (vector, not raster) into: /Users/I074560/projects/experiments/optimizer/paper/figs/
- Style: clean publication look. serif font (mathtext 'cm' / 'DejaVu Serif'), font size ~9-11, figure width ~3.3in (single column) except the method schematic which may be ~5.5in wide. No chartjunk, no top/right spines on data plots, light grid only where it helps, colorblind-safe palette (e.g. blues/oranges/greens, with the Weighted-Muon series highlighted in a strong accent color). Tight bbox. Save with bbox_inches='tight', dpi=300 (vector still).
- Each figure is one self-contained matplotlib script; you may put them in /Users/I074560/projects/experiments/optimizer/paper/figs/make_figs.py and run it once. Keep the script in the repo.
- After running, verify all 5 PDFs exist and are non-empty.

FIGURES (exact filenames):

1) fig_method.pdf  -- a left-to-right block/flow schematic of ONE Weighted-Muon update step (this is a diagram, drawn with matplotlib patches/annotate, NOT a data plot). Boxes connected by arrows:
   gradient g  ->  momentum EMA  M = b1*M + (1-b1)*g
   g also feeds  ->  row RMS r = sqrt(EMA(mean_cols g^2)) and col RMS c = sqrt(EMA(mean_rows g^2))
   form metric  A = diag(r^p), B = diag(c^p)   (p = 1 at the optimum)
   whiten:  M~ = A^{-1} M B^{-1}
   polar (Newton-Schulz):  O = polar(M~)  (nearest orthogonal)
   unwhiten:  U0 = A^{-1} O B^{-1}
   spectral scale:  U = U0 * sqrt(max(1, rows/cols))
   update:  W <- W - lr * U
   Make it legible and elegant; group the r/c/A/B path visually as "the metric". Title it nothing (no suptitle); keep it caption-ready.

2) fig_exponent.pdf  -- the exponent ablation. x = exponent a (0, .125, .25, .5, .75, 1.0), y = nanoGPT val loss from exponent_sweep.val. Line+markers, U-shaped. Mark the optimum a=0.5 (val 1.602) with an error bar (val_sd_at_opt) and a labelled point. Draw a horizontal dashed reference line at the a=0 value (canonical Muon, 1.642) and annotate "a=0 and a=1 reduce to canonical Muon". y-label "nanoGPT val loss", x-label "second-moment exponent a  (RMS power p = 2a)".

3) fig_pareto.pdf  -- Pareto scatter of the matched nanoGPT table (nanogpt_matched.rows): x = wall-clock seconds, y = val loss. One point per optimizer, labelled, with a small horizontal error bar... actually use a vertical error bar = sd on val loss. Highlight Weighted-Muon (accent color, larger marker). Annotate each point with its name. Add a faint arrow or text "better" pointing toward the bottom-left. x-label "wall-clock (s, 1500 steps)", y-label "val loss".

4) fig_mnist.pdf  -- horizontal or vertical bar chart of mnist_matched.rows: test accuracy with sd error bars for SOAP, DAE, AdamW, Weighted-Muon, Muon (keep that order). Highlight Weighted-Muon and Muon to visually show WM rescues Muon (draw a small bracket/annotation of the +0.0047 gain from Muon to WM). y-axis can start near 0.96 to show separation (label it as a broken/zoomed axis honestly, e.g. ylim 0.962-0.978). y-label "MNIST test accuracy".

5) fig_graft.pdf  -- bar chart of graft_ablation.rows (val loss, sd error bars): "WM (own mag)", "WM + graft-Muon mag", "WM + graft-Adam mag", "WM + a-warmup(50)". Draw a horizontal dashed reference line at the canonical Muon value 1.6463 labelled "Muon". Highlight that WM and WM+graft-Muon are equal (the win is the direction/metric, not the magnitude) and that graft-Adam magnitude hurts. y-label "nanoGPT val loss". ylim to show separation honestly (e.g. 1.60-1.66).

Keep total runtime short. Report the list of generated files when done.
