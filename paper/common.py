"""Shared helpers for the paper scripts: result files, display names, the SER scale and the figure style."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "out"

GENERATORS = ("rag_gesture_retrieval", "semtalk", "mambatalk", "syntalker", "disco", "streamtalk", "rag_gesture_no_retrieval",
              "gesturelsm", "camn", "emage", "miburi")
DATASETS = ("grw", "seamless", "beat2")

INK, AMBER, INDIGO, GREY = "#111827", "#b45309", "#4338ca", "#64748b"
XLIM, XTICKS = (1170, 1615), (1200, 1300, 1400, 1500, 1600)


def load(name: str, folder: Path = RESULTS) -> dict:
    return json.loads((Path(folder) / name).read_text())


def ser(w):
    """Win rate -> SER (Elo scale, 1500 = on par with the human references)."""
    w = np.clip(np.asarray(w, dtype=np.float64), 1e-6, 1 - 1e-6)
    return 1500 + 400 * np.log10(w / (1 - w))


def out_dir() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def sans_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def f3(x) -> str:
    return f"{x:.3f}"


def pct(x, nd=1) -> str:
    return f"{100 * x:.{nd}f}\\%"


def signed(x, nd=3) -> str:
    return f"{x:+.{nd}f}"
