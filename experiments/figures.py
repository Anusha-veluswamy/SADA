"""Paper figures (vector PDF + 300-dpi PNG) regenerated from cached results.

python experiments/figures.py --runs results/runs --unsw results/unsw --seed 11 --out results/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral_ids.localization import STRUCTURAL_SCORE_THRESHOLD  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SHADE = "#0b0b0b", "#52514e", "#e6e5e1", "#f0efec"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.0,
})
BLOCKS = (("DDoS", 251, 275), ("C2", 276, 300), ("MITM", 301, 325), ("Scan", 326, 350))


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def alarm_strip(ax, x, flags, color, y):
    ax.scatter(x[flags], np.full(flags.sum(), y), marker="|", s=40, color=color, linewidths=1.0)


def simulation_figure(runs: Path, seed: int, out: Path):
    d = np.load(runs / f"seed_{seed:03d}.npz")
    x = np.arange(1, 501)
    dl = d["spectral"][:, 3]
    z = (dl - dl[:150].mean()) / dl[:150].std()
    s = d["structural_score_all"].astype(float).copy()
    s[:150] = np.nan  # the structural model is fitted on the calibration windows, not scored on them
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax in axes:
        for name, a, b in BLOCKS:
            ax.axvspan(a - 0.5, b + 0.5, color=SHADE, zorder=0, lw=0)
        ax.axvline(150.5, color=MUTED, lw=0.6, ls=":")
    ax = axes[0]
    ax.plot(x, z, color=BLUE)
    ax.axhline(4, color=MUTED, lw=0.6, ls="--")
    ax.text(503, 4, "gate |z|=4", va="center", fontsize=7, color=MUTED)
    top = np.nanmax(z)
    alarm_strip(ax, x, d["cusum"] | d["ph"], BLUE, top * 1.05)
    ax.set_ylim(top=top * 1.35)
    ax.set_ylabel("‖ΔL‖$_F$ z-score")
    ax.set_title("(a) Spectral channel: CUSUM/Page-Hinkley on Laplacian features (ticks = alarms)",
                 loc="left", fontsize=8, color=INK)
    for name, a, b in BLOCKS:
        ax.text((a + b) / 2, top * 1.22, name, ha="center", fontsize=6, color=MUTED)
    ax.text(75, top * 1.22, "calibration", ha="center", fontsize=6, color=MUTED)
    ax = axes[1]
    ax.plot(x, s, color=ORANGE)
    ax.axhline(STRUCTURAL_SCORE_THRESHOLD, color=MUTED, lw=0.6, ls="--")
    ax.text(503, STRUCTURAL_SCORE_THRESHOLD, f"τ={STRUCTURAL_SCORE_THRESHOLD:g}", va="center", fontsize=7, color=MUTED)
    alarm_strip(ax, x, d["structural"], ORANGE, np.nanmax(s) * 1.08)
    ax.set_ylabel("max node residual score")
    ax.set_xlabel("window (60 s)")
    ax.set_title("(b) Structural channel: rare/excess edges relative to the calibration model",
                 loc="left", fontsize=8, color=INK)
    ax.set_xlim(1, 500)
    save(fig, out, "fig_detection_simulation")


def unsw_figure(unsw: Path, out: Path):
    f = pd.read_csv(unsw / "unsw_spectral_features.csv")
    f = f.sort_values("original_window").reset_index(drop=True)
    x = np.arange(len(f))
    cal = f.index >= len(f) - 150
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.2), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax in axes:
        att = f.label.values == 1
        starts = np.where(np.diff(np.r_[0, att.astype(int)]) == 1)[0]
        ends = np.where(np.diff(np.r_[att.astype(int), 0]) == -1)[0]
        for a, b in zip(starts, ends):
            ax.axvspan(a - 0.5, b + 0.5, color=SHADE, zorder=0, lw=0)
        ax.axvspan(x[cal].min() - 0.5, x.max() + 0.5, color="#dfe9f7", zorder=0, lw=0)
    axes[0].step(x, f.zero_eigenvalue_multiplicity, where="mid", color=BLUE)
    axes[0].set_ylabel("zero-eigenvalue\nmultiplicity $m_0$")
    axes[0].set_title("(a) Connected components among active hosts (grey = attack minutes, blue = calibration)", loc="left", fontsize=8, color=INK)
    axes[1].plot(x, f.laplacian_change_norm / f.laplacian_change_norm[cal].mean(), color=ORANGE)
    axes[1].set_ylabel("‖ΔL‖$_F$ / calibration mean")
    axes[1].set_title("(b) Laplacian change norm: attack traffic is too small to move it", loc="left",
                      fontsize=8, color=INK)
    axes[1].set_xlabel("minute of capture (UNSW-NB15 part 1, empty minutes removed)")
    axes[1].set_xlim(0, len(f) - 1)
    save(fig, out, "fig_detection_unsw")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--unsw", default="results/unsw")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    simulation_figure(Path(a.runs), a.seed, out)
    unsw_figure(Path(a.unsw), out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
