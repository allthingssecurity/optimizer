#!/usr/bin/env python3
"""Generate publication figures for the Weighted-Muon paper."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figs"
CACHE_DIR = Path(tempfile.gettempdir()) / "weighted_muon_plot_cache"
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR / "xdg"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


DATA_PATH = ROOT / "data" / "results.json"

ACCENT = "#D55E00"
BLUE = "#0072B2"
GREEN = "#009E73"
SKY = "#56B4E9"
YELLOW = "#E69F00"
PURPLE = "#CC79A7"
GRAY = "#6F6F6F"
LIGHT = "#F3F5F7"
DARK = "#222222"


def load_data() -> dict:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    )


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / name, bbox_inches="tight", dpi=300)
    plt.close(fig)


def row_by_name(rows: list[dict], name: str) -> dict:
    for row in rows:
        if row["name"] == name:
            return row
    raise KeyError(name)


def draw_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    fc: str = "white",
    ec: str = "#333333",
    lw: float = 0.9,
    fontsize: float = 8.8,
) -> FancyBboxPatch:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=DARK,
        linespacing=1.25,
    )
    return box


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#4A4A4A",
    lw: float = 1.0,
    rad: float = 0.0,
    linestyle: str = "-",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=lw,
            color=color,
            linestyle=linestyle,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
        )
    )


def make_method() -> None:
    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    ax.set_axis_off()
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 7)

    box_w = 2.4
    box_h = 1.1
    main_y = 2.4
    main_lefts = [0.3, 3.1, 5.9, 8.7, 11.5, 14.3]
    main_centers = [left + box_w / 2 for left in main_lefts]
    metric_w = 3.2
    metric_h = 1.1
    metric_y = 5.2
    metric_a_x = 4.3
    metric_b_x = 7.6
    spectral = "#2D79B7"
    metric_color = "#D88A2D"

    metric_panel = FancyBboxPatch(
        (2.35, 4.36),
        6.9,
        1.7,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        linewidth=0,
        facecolor=metric_color,
        alpha=0.08,
        zorder=0,
    )
    ax.add_patch(metric_panel)
    ax.text(
        5.8,
        6.4,
        r"the metric ($a=0$ -> canonical Muon)",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY,
        fontstyle="italic",
    )

    def pipeline_box(
        center: tuple[float, float],
        width: float,
        height: float,
        title: str,
        formula: str,
        *,
        ec: str = "#777777",
        fc: str = "white",
        title_size: float = 9.0,
        formula_size: float = 7.5,
        formula_y_offset: float = -0.22,
    ) -> None:
        x = center[0] - width / 2
        y = center[1] - height / 2
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.13",
            linewidth=1.1,
            edgecolor=ec,
            facecolor=fc,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            center[0],
            center[1] + 0.23,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=DARK,
            zorder=3,
        )
        ax.text(
            center[0],
            center[1] + formula_y_offset,
            formula,
            ha="center",
            va="center",
            fontsize=formula_size,
            color=DARK,
            linespacing=1.12,
            zorder=3,
        )

    main_boxes = [
        ("gradient", r"$g$", "#777777", "white", 7.5, -0.22),
        ("momentum", r"$M\!\leftarrow\!\beta_1 M+(1-\beta_1)g$", "#777777", "white", 6.9, -0.22),
        ("whiten", r"$\tilde M=A^{-1}MB^{-1}$", spectral, "#F7FBFE", 7.5, -0.22),
        ("polar (NS)", r"$O=\mathrm{polar}(\tilde M)$", spectral, "#F7FBFE", 7.5, -0.22),
        ("unwhiten", r"$U_0=A^{-1}OB^{-1}$", spectral, "#F7FBFE", 7.5, -0.22),
        ("update", r"$W\leftarrow W-\eta\,\gamma U_0$", GREEN, "#F7FBF8", 7.2, -0.22),
    ]
    for center_x, (title, formula, ec, fc, fsize, yoff) in zip(main_centers, main_boxes):
        pipeline_box((center_x, main_y), box_w, box_h, title, formula, ec=ec, fc=fc, formula_size=fsize, formula_y_offset=yoff)

    pipeline_box(
        (metric_a_x, metric_y),
        metric_w,
        metric_h,
        "row/col RMS",
        r"$r,c=\sqrt{\mathrm{EMA}(g^2)}$",
        formula_size=7.4,
    )
    pipeline_box(
        (metric_b_x, metric_y),
        metric_w,
        metric_h,
        "metric factors",
        r"$A=\mathrm{diag}(r)^{a},\,B=\mathrm{diag}(c)^{a}$",
        formula_size=6.9,
    )

    for left in main_lefts[:-1]:
        arrow(ax, (left + box_w, main_y), (left + 2.8, main_y), lw=1.0)
    arrow(ax, (main_centers[0], main_y + box_h / 2), (metric_a_x - metric_w / 2, metric_y - 0.18), rad=0.12)
    arrow(ax, (metric_a_x + metric_w / 2, metric_y), (metric_b_x - metric_w / 2, metric_y), lw=1.0)
    arrow(
        ax,
        (metric_b_x - 0.45, metric_y - metric_h / 2),
        (main_centers[2], main_y + box_h / 2),
        color=metric_color,
        lw=1.0,
        linestyle=(0, (3, 2)),
        rad=-0.12,
    )
    arrow(
        ax,
        (metric_b_x + 0.45, metric_y - metric_h / 2),
        (main_centers[4], main_y + box_h / 2),
        color=metric_color,
        lw=1.0,
        linestyle=(0, (3, 2)),
        rad=0.12,
    )
    save(fig, "fig_method.pdf")


def make_exponent(data: dict) -> None:
    exp = data["exponent_sweep"]
    a = np.asarray(exp["a"], dtype=float)
    val = np.asarray(exp["val"], dtype=float)
    opt_idx = int(np.argmin(val))
    opt_a = float(a[opt_idx])
    opt_val = float(val[opt_idx])
    ref_val = float(val[np.where(a == 0.0)[0][0]])

    fig, ax = plt.subplots(figsize=(3.3, 2.25))
    ax.plot(a, val, color=BLUE, lw=1.6, marker="o", markersize=4.2)
    ax.errorbar(
        [opt_a],
        [opt_val],
        yerr=[float(exp["val_sd_at_opt"])],
        fmt="o",
        color=ACCENT,
        ecolor=ACCENT,
        elinewidth=1.0,
        capsize=2.5,
        markersize=5.5,
        zorder=5,
    )
    ax.axhline(ref_val, color=GRAY, lw=0.9, ls=(0, (3, 2)), alpha=0.8)
    ax.annotate(
        "optimum",
        xy=(opt_a, opt_val),
        xytext=(opt_a + 0.09, opt_val + 0.006),
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ACCENT),
        fontsize=8.5,
        color=ACCENT,
    )
    ax.annotate(
        r"$a=0$ and $a=1$ reduce" "\n" r"to canonical Muon",
        xy=(0.73, ref_val),
        xytext=(0.44, ref_val + 0.008),
        arrowprops=dict(arrowstyle="-", lw=0.7, color=GRAY),
        fontsize=8.1,
        color=GRAY,
    )
    ax.set_xlabel(r"second-moment exponent $a$  (RMS power $p=2a$)")
    ax.set_ylabel("nanoGPT val loss")
    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(min(val) - 0.009, max(val) + 0.012)
    ax.set_xticks(a)
    ax.set_xticklabels(["0", ".125", ".25", ".5", ".75", "1"])
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    despine(ax)
    save(fig, "fig_exponent.pdf")


def make_pareto(data: dict) -> None:
    rows = data["nanogpt_matched"]["rows"]
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    palette = {"AdamW": GRAY, "Muon": BLUE, "SOAP": GREEN, "Weighted-Muon": ACCENT}
    offsets = {
        "AdamW": (7, 7),
        "Muon": (-7, 8),
        "SOAP": (-9, 0),
        "Weighted-Muon": (6, -5),
    }
    align = {
        "AdamW": ("left", "bottom"),
        "Muon": ("right", "bottom"),
        "SOAP": ("right", "center"),
        "Weighted-Muon": ("left", "top"),
    }
    for row in rows:
        name = row["name"]
        is_wm = name == "Weighted-Muon"
        ax.errorbar(
            row["sec"],
            row["mean"],
            yerr=row["sd"],
            fmt="o",
            color=palette.get(name, BLUE),
            ecolor=palette.get(name, BLUE),
            elinewidth=0.9,
            capsize=2.3,
            markersize=6.2 if is_wm else 4.6,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4 if is_wm else 3,
        )
        ax.annotate(
            name,
            xy=(row["sec"], row["mean"]),
            xytext=offsets.get(name, (5, 5)),
            textcoords="offset points",
            fontsize=8.0,
            color=DARK,
            ha=align.get(name, ("left", "bottom"))[0],
            va=align.get(name, ("left", "bottom"))[1],
        )

    xs = [row["sec"] for row in rows]
    ys = [row["mean"] for row in rows]
    ax.annotate(
        "better",
        xy=(min(xs) + 1.5, min(ys) + 0.006),
        xytext=(min(xs) + 12, min(ys) + 0.055),
        arrowprops=dict(arrowstyle="-|>", color="#B8B8B8", lw=0.9),
        color="#9A9A9A",
        fontsize=8.3,
        ha="center",
    )
    ax.set_xlabel("wall-clock (s, 1500 steps)")
    ax.set_ylabel("val loss")
    ax.set_xlim(min(xs) - 4, max(xs) + 7)
    ax.set_ylim(min(ys) - 0.018, max(ys) + 0.035)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    despine(ax)
    save(fig, "fig_pareto.pdf")


def make_mnist(data: dict) -> None:
    requested_order = ["SOAP", "DAE", "AdamW", "Weighted-Muon", "Muon"]
    rows_by = {row["name"]: row for row in data["mnist_matched"]["rows"]}
    rows = [rows_by[name] for name in requested_order]
    means = np.asarray([row["mean"] for row in rows], dtype=float)
    sds = np.asarray([row["sd"] for row in rows], dtype=float)
    names = [row["name"] for row in rows]
    colors = [GREEN, SKY, GRAY, ACCENT, BLUE]

    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    x = np.arange(len(rows))
    ax.bar(x, means, yerr=sds, color=colors, edgecolor="white", linewidth=0.5, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right")
    ax.set_ylabel("MNIST test accuracy")
    ax.set_ylim(0.962, 0.978)
    ax.text(
        0.01,
        0.98,
        "zoomed y-axis",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color=GRAY,
    )

    wm_idx = names.index("Weighted-Muon")
    muon_idx = names.index("Muon")
    wm = float(means[wm_idx])
    muon = float(means[muon_idx])
    gain = wm - muon
    y = max(wm + sds[wm_idx], muon + sds[muon_idx]) + 0.0011
    ax.plot([muon_idx, muon_idx, wm_idx, wm_idx], [y - 0.00035, y, y, y - 0.00035], color=DARK, lw=0.8)
    ax.text(
        (muon_idx + wm_idx) / 2,
        y + 0.00035,
        rf"$+{gain:.4f}$",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=DARK,
    )
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    despine(ax)
    save(fig, "fig_mnist.pdf")


def make_graft(data: dict) -> None:
    rows = data["graft_ablation"]["rows"]
    means = np.asarray([row["mean"] for row in rows], dtype=float)
    sds = np.asarray([row["sd"] for row in rows], dtype=float)
    labels = [row["name"] for row in rows]
    muon_ref = float(row_by_name(data["nanogpt_matched"]["rows"], "Muon")["mean"])

    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    x = np.arange(len(rows))
    colors = [ACCENT, YELLOW, GRAY, GREEN]
    ax.bar(x, means, yerr=sds, color=colors, edgecolor="white", linewidth=0.5, capsize=2.5)
    ax.axhline(muon_ref, color=BLUE, lw=0.9, ls=(0, (3, 2)))
    ax.text(len(rows) - 0.35, muon_ref + 0.001, "Muon", color=BLUE, fontsize=8.2, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["WM\nown", "WM +\nMuon mag", "WM +\nAdam mag", "WM +\nwarmup"],
        ha="center",
    )
    ax.set_ylabel("nanoGPT val loss")
    ax.set_ylim(1.60, 1.66)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)

    equal_y = min(means[0], means[1]) - 0.006
    ax.annotate(
        "same loss:\ndirection wins",
        xy=(0.5, equal_y),
        xytext=(0.5, 1.603),
        ha="center",
        va="top",
        fontsize=7.8,
        color=ACCENT,
        arrowprops=dict(arrowstyle="-[,widthB=2.7", lw=0.8, color=ACCENT),
    )
    ax.annotate(
        "Adam magnitude hurts",
        xy=(2, means[2]),
        xytext=(1.15, 1.656),
        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=GRAY),
        fontsize=7.8,
        color=GRAY,
    )
    despine(ax)
    save(fig, "fig_graft.pdf")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    data = load_data()
    make_method()
    make_exponent(data)
    make_pareto(data)
    make_mnist(data)
    make_graft(data)


if __name__ == "__main__":
    main()
