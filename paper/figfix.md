Two fixes to the existing figure generator at
/Users/I074560/projects/experiments/optimizer/paper/figs/make_figs.py
Run it with /Users/I074560/projects/experiments/optimizer/.venv/bin/python and re-emit the PDFs into paper/figs/. Keep the other three figures unchanged.

FIX 1 (critical) -- fig_method.pdf is unreadable: the boxes and their formula text overlap badly. Redraw it from scratch as a clean, non-overlapping left-to-right pipeline. Concrete layout rules:
- Wide canvas: figure size about 9.0in x 3.4in, axes off, xlim(0,18), ylim(0,7).
- MAIN ROW of 6 rounded boxes along y=2.4, each box width 2.4 and height 1.1, left edges at x = 0.3, 3.1, 5.9, 8.7, 11.5, 14.3 (so there is a 0.4 gap between consecutive boxes). Centers therefore at x = 1.5, 4.3, 7.1, 9.9, 12.7, 15.5.
  Box contents (title line, bold, ~9pt; formula line below it, ~7.5pt math, must fit inside the box width -- shrink or split if needed):
    1. "gradient"        /  $g$
    2. "momentum"        /  $M=\beta_1 M+(1-\beta_1)g$   (if too wide, use $M\!\leftarrow\!\beta_1 M+(1-\beta_1)g$ at ~7pt)
    3. "whiten"          /  $\tilde M=A^{-1}MB^{-1}$
    4. "polar (NS)"      /  $O=\mathrm{polar}(\tilde M)$
    5. "unwhiten"        /  $U_0=A^{-1}OB^{-1}$
    6. "update"          /  $W\leftarrow W-\eta\,\gamma U_0$
  Draw a straight arrow from each box to the next (from right edge of box i to left edge of box i+1), along y=2.4.
- METRIC BRANCH on a second row, clearly above, y=5.2. Two rounded boxes:
    A. center x=4.3 (above box 2/3 region), width 3.2, "row/col RMS" / $r,c=\sqrt{\mathrm{EMA}(g^2)}$
    B. center x=7.6, width 3.2, "metric factors" / $A=\mathrm{diag}(r)^{a},\,B=\mathrm{diag}(c)^{a}$
  Arrow from gradient box (box 1, top edge) up and right into box A. Arrow A->B. Then TWO arrows coming DOWN from box B: one into the top of the "whiten" box (box 3) and one into the top of the "unwhiten" box (box 5). Make these two downward arrows a distinct lighter color (e.g. a muted orange) and/or dashed so the metric path is visually separable.
- Put a light rounded background rectangle behind boxes A and B spanning the metric branch, very light fill (alpha ~0.08), with a small italic gray label "the metric (a=0 -> canonical Muon)" placed ABOVE the branch at about y=6.4, not overlapping any box.
- Use a clean accent color for boxes 3,4,5 outline (the spectral core) and a green outline for the update box; neutral gray for the rest. No title. bbox_inches='tight'.
- The single most important requirement: NO overlapping text. Every formula must sit fully inside its box; if a formula is too wide, reduce its fontsize or split it across two lines within the box. Verify by eye that nothing collides.

FIX 2 (minor) -- fig_pareto.pdf: the point labels sit on top of their markers. Offset each optimizer label so it does not touch its marker (e.g. place "AdamW" above-right, "Muon" above-left, "SOAP" left, "Weighted-Muon" below its point with a few points of padding using annotate xytext offsets). Keep everything else identical.

After running, confirm both fig_method.pdf and fig_pareto.pdf were rewritten and are non-empty. Leave fig_exponent.pdf, fig_mnist.pdf, fig_graft.pdf untouched.
