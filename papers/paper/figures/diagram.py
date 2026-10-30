"""Draws the system diagram (figures/system.pdf): one Mac running the engine loop, the resident 4-bit base
shared by serving rows and the training job, and the hub. Run: python3 papers/paper/figures/diagram.py"""

import os

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RED = "#e8251b"
INK = "#1a1a1a"
GREY = "#8c8c8c"
PALE = "#f3f3f3"
REDPALE = "#fde9e7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.set_xlim(0, 100)
ax.set_ylim(0, 46)
ax.axis("off")


def box(x, y, w, h, text="", fc="white", ec=INK, lw=0.7, color=INK, size=8, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size, weight=weight)


def arrow(x0, y0, x1, y1, color=INK, style="-|>", lw=0.7, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls))


# The Mac
box(34, 2, 64, 42, fc="white", ec=GREY, lw=0.6)
ax.text(35.5, 41.3, "one Mac (uli-node)", fontsize=8, color=GREY, va="center")

# Engine loop strip
box(36, 27.5, 59, 10, fc=PALE, ec="none")
ax.text(37.5, 35.6, "engine loop (EngineV2)", fontsize=7.5, color=INK, va="center")
x = 38
for w, kind in [(6, "s"), (1.6, "t"), (1.6, "t"), (1.6, "t"), (8, "s"), (1.6, "t"), (1.6, "t"), (5, "s"), (1.6, "t"), (1.6, "t"), (1.6, "t"), (1.6, "t"), (6, "s")]:
    box(x, 29.3, w - 0.35, 4, fc=INK if kind == "s" else RED, ec="none")
    x += w
ax.text(38, 27.9, "serving step", fontsize=6.5, color=INK, va="center")
ax.text(55, 27.9, "training piece, one per idle call", fontsize=6.5, color=RED, va="center")

# Shared base and adapter bank
box(36, 6, 59, 17, fc="white", ec=INK)
box(38, 14.5, 55, 6.5, "Qwen3.5-9B, 4-bit, resident once", fc=PALE, ec="none", size=8)
ax.text(38, 12.6, "adapter rows, bound per request", fontsize=6.5, color=GREY, va="center")
box(38, 7.5, 12, 4, "adapter A", ec=INK, size=7)
box(51.5, 7.5, 12, 4, "adapter B", ec=INK, size=7)
box(65, 7.5, 12, 4, "base only", ec=GREY, color=GREY, size=7)
box(78.5, 7.5, 14.5, 4, "job adapter", fc=REDPALE, ec=RED, color=RED, size=7)
arrow(66, 27.2, 66, 23.3, color=INK)
arrow(86, 27.2, 86, 11.8, color=RED)
ax.text(87, 19, "train", fontsize=6.5, color=RED, va="center")

# Requests and hub
box(2, 30, 21, 8, "requests\n/v1/chat/completions", ec=INK, size=7)
arrow(12.5, 29.8, 12.5, 23.2, color=INK)
arrow(23.2, 21.5, 35.8, 32, color=INK)
ax.text(28.2, 27.6, "chat,\nproxied", fontsize=6.2, ha="center", va="center", color=GREY, linespacing=1.1)
box(2, 6, 21, 17, fc="white", ec=INK)
ax.text(12.5, 20.5, "hub", fontsize=8, ha="center", va="center", weight="bold")
ax.text(12.5, 13.2, "jobs, datasets,\ncheckpoints, adapters,\nrouting", fontsize=6.8, ha="center", va="center", color=INK, linespacing=1.3)
arrow(23.2, 17, 33.8, 17, color=INK, style="<|-|>")
ax.text(28.5, 18.6, "heartbeat\nevery 2 s", fontsize=6.2, ha="center", va="bottom", color=GREY, linespacing=1.1)
ax.text(28.3, 15.2, "checkpoint\nevery 25 updates", fontsize=5.8, ha="center", va="top", color=GREY, linespacing=1.1)

fig.savefig(os.path.join(HERE, "system.pdf"), bbox_inches="tight", pad_inches=0.02)
print("system.pdf")
