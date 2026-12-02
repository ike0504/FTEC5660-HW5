#!/usr/bin/env python3
"""Make the two figures used in README.md: the loop diagram and the score chart.

    python tools/make_assets.py            # both (chart needs history.csv)
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
INK = "#1a1a1a"
MUTED = "#5b6470"
BLUE = "#1f4e79"
BLUE_L = "#e8eef6"
GREY_L = "#f2f3f5"
GREEN = "#1f6f4a"
GREEN_L = "#e6f1ea"
AMBER_L = "#fdf3e3"


def box(ax, x, y, w, h, text, face=BLUE_L, edge=BLUE, size=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.1, facecolor=face, edgecolor=edge))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, weight=weight, linespacing=1.45)


def arrow(ax, p, q, text="", style="-|>", rad=0.0, color=MUTED, size=8, off=(0, 0)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11,
                                 linewidth=1.1, color=color,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text,
                ha="center", va="center", fontsize=size, color=MUTED,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))


def diagram() -> None:
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # row 1 — answer last quarter's questions
    box(ax, 0.03, 0.70, 0.21, 0.14, "Instructions  $I_k$", face=AMBER_L,
        edge="#b7791f", weight="bold")
    box(ax, 0.30, 0.70, 0.30, 0.14,
        "Analyst  llm (T=0)\nreads the row $\\rightarrow$ writes formula\n"
        "$\\rightarrow$ calc() evaluates it")
    box(ax, 0.66, 0.70, 0.31, 0.14,
        "learn.json · 80 answered questions\ncompare with the desk's number")

    # row 2 — find the mistakes, rewrite, test the rewrite, keep or drop
    box(ax, 0.66, 0.42, 0.31, 0.14,
        "Mistakes · 8 wrong rows,\na few of each kind\n+ numeric evidence table",
        face=GREY_L, edge=MUTED)
    box(ax, 0.38, 0.42, 0.24, 0.14,
        "Optimizer  llm_creative (T=0.8)\nvariant A and variant B\n"
        "$\\rightarrow$ candidate $I'$",
        face=GREEN_L, edge=GREEN, size=8.2)
    box(ax, 0.03, 0.42, 0.31, 0.14,
        "Test $I'$ on check.json\n100 held-out questions\n"
        "keep only if score $>$ best $+$ 1.0",
        face=AMBER_L, edge="#b7791f", weight="bold", size=8.4)

    box(ax, 0.03, 0.10, 0.94, 0.14,
        "When the loop stops:  best instructions $I^{*}$   $\\rightarrow$   "
        "test.json, 100 new questions   $\\rightarrow$   final score",
        face=BLUE, edge=BLUE, size=10)

    ax.text(0.5, 0.945, "Self-improving analyst: learn the house style, then keep only what scores better",
            ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(0.5, 0.035, "at most 5 rounds · at most 1,500 model calls · stop after two rounds without a keep, "
                        "or when check reaches 97%", ha="center", va="center", fontsize=8.4, color=MUTED)

    arrow(ax, (0.24, 0.77), (0.30, 0.77))
    arrow(ax, (0.60, 0.77), (0.66, 0.77))
    ax.text(0.63, 0.875, "80 answers", ha="center", va="center", fontsize=8, color=MUTED)
    arrow(ax, (0.815, 0.70), (0.815, 0.56), "the mistakes")
    arrow(ax, (0.66, 0.49), (0.62, 0.49))
    arrow(ax, (0.38, 0.49), (0.34, 0.49))
    arrow(ax, (0.135, 0.56), (0.135, 0.70))
    ax.text(0.150, 0.630, "yes $\\rightarrow$ $I_{k+1}=I'$\nno $\\rightarrow$ keep $I_k$",
            ha="left", va="center", fontsize=8, color=MUTED, linespacing=1.5)
    arrow(ax, (0.135, 0.42), (0.135, 0.24), "loop ends", off=(0.045, 0))

    fig.savefig(ASSETS / "loop.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote assets/loop.png")


def chart() -> None:
    rows = list(csv.DictReader((ROOT / "history.csv").open(encoding="utf-8")))
    rounds = [int(r["round"]) for r in rows]
    scores = [float(r["check_score"]) for r in rows]
    kept = [str(r["kept"]).strip().lower() in ("true", "1") for r in rows]

    test_score = None
    if (ROOT / "results.csv").exists():
        res = list(csv.DictReader((ROOT / "results.csv").open(encoding="utf-8")))
        if res:
            test_score = 100 * sum(int(r["correct"]) for r in res) / len(res)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1),
                                   gridspec_kw={"width_ratios": [2.25, 1]})
    ax1.plot(rounds, scores, color=BLUE, linewidth=1.5, zorder=2)
    for x, y, k in zip(rounds, scores, kept):
        ax1.scatter([x], [y], s=95, zorder=4,
                    facecolor=GREEN if k else "white", edgecolor=GREEN if k else BLUE,
                    linewidth=1.5)
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 11),
                     ha="center", fontsize=8.6, color=INK)
    ax1.scatter([], [], s=70, facecolor=GREEN, edgecolor=GREEN, label="kept")
    ax1.scatter([], [], s=70, facecolor="white", edgecolor=BLUE,
                label="start / rejected")
    ax1.set_xlabel("round of improve()")
    ax1.set_ylabel("accuracy on check.json (%)")
    ax1.set_title("Check score per round", fontsize=10.5, color=INK)
    ax1.set_xticks(rounds)
    ax1.set_xlim(min(rounds) - 0.35, max(rounds) + 0.35)
    ax1.grid(axis="y", color="#e3e6ea", linewidth=0.8)
    ax1.set_axisbelow(True)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.set_ylim(max(0, min(scores) - 4), 103)
    ax1.legend(frameon=False, fontsize=8.4, loc="lower right")

    rejected = [f"round {x}" for x, k in zip(rounds, kept) if not k and x != rounds[0]]
    if rejected:
        ax1.text(0.02, 0.06, "rejected by the +1.0 margin: " + ", ".join(rejected),
                 transform=ax1.transAxes, fontsize=8, color=MUTED)

    if test_score is not None:
        ax2.bar([0], [test_score], width=0.46, color=BLUE)
        ax2.text(0, test_score + 1.5, f"{test_score:.1f}%", ha="center", fontsize=12,
                 color=INK, weight="bold")
        ax2.set_ylim(0, 108)
    ax2.set_xticks([0])
    ax2.set_xticklabels(["test.json\n(100 questions)"], fontsize=8.6)
    ax2.set_title("Final test score", fontsize=10.5, color=INK)
    ax2.grid(axis="y", color="#e3e6ea", linewidth=0.8)
    ax2.set_axisbelow(True)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(ASSETS / "scores.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote assets/scores.png")


if __name__ == "__main__":
    if not ASSETS.exists():
        ASSETS.mkdir()
    diagram()
    if (ROOT / "history.csv").exists():
        chart()
