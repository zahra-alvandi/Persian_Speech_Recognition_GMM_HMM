"""Draw the system pipeline diagram used in the README."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "pipeline.png"
BG, FG, MUTED = "#0d1117", "#e6edf3", "#8b949e"
plt.rcParams.update({"figure.facecolor": BG, "savefig.facecolor": BG, "text.color": FG})


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=color + "22", ec=color, lw=2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=12, weight="bold", color=color)
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=9, color=FG)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=MUTED, lw=1.8))


fig, ax = plt.subplots(figsize=(16, 6.2))
ax.set_xlim(0, 24)
ax.set_ylim(0, 9.3)
ax.axis("off")
ax.text(12, 8.8, "Persian Speech Recognition with MFCC + DTW", ha="center", fontsize=17, weight="bold")

stages = [("AudioRecorder", "16 kHz capture, trim\n300–3400 Hz band-pass\nnormalisation", "#58a6ff"),
          ("FeatureExtractor", "13 MFCC + Δ + ΔΔ\nmean-variance norm.\ngrid-searched params", "#a371f7"),
          ("DTW", "Sakoe–Chiba band\neuclid / cosine /\ncorrelation metrics", "#d29922")]
for i, (t, s, c) in enumerate(stages):
    box(ax, 0.4 + i * 4.6, 4.6, 3.8, 2.9, t, s, c)
    if i:
        arrow(ax, (0.4 + i * 4.6 - 0.75, 6.05), (0.4 + i * 4.6 - 0.05, 6.05))

box(ax, 15.0, 5.9, 4.4, 2.2, "Isolated-word ASR", "averaged templates per word\nnearest template + rejection", "#3fb950")
box(ax, 15.0, 2.6, 4.4, 2.6, "Keyword spotting", "subsequence DTW sliding\nover continuous speech\nmulti-template, garbage model", "#f85149")
arrow(ax, (14.25, 6.3), (14.95, 7.0))
arrow(ax, (14.25, 5.6), (14.95, 4.2))
box(ax, 20.1, 5.9, 3.6, 2.2, "100 %", "held-out isolated words\n(6 classes)", "#3fb950")
box(ax, 20.1, 2.6, 3.6, 2.6, "F1 0.78", "P 82.5 %  R 74.3 %\non 0.12 h annotated\ncontinuous speech", "#f85149")
arrow(ax, (19.45, 7.0), (20.05, 7.0))
arrow(ax, (19.45, 3.9), (20.05, 3.9))
box(ax, 4.9, 0.4, 9.0, 2.6, "Tkinter GUI + evaluation",
    "record / load audio, show detections on the waveform\nDET & precision–recall curves, noise and speech-rate robustness", "#39c5cf")
arrow(ax, (14.95, 3.0), (13.95, 2.2))
fig.savefig(OUT, dpi=130, bbox_inches="tight")
