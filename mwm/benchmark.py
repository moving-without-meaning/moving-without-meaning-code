"""The SER benchmark file and the evaluation of one generator on it.

``data/benchmark/benchmark.json.gz`` holds, for each of the 2,148 windows (GRW 606, Seamless 1,099, BEAT2 443):
its marked word, every scored word of its sentence with its time in the clip, the 40 unrelated sentences of each, and
the adjusted scores of the human references for each word (scored once with the released judge). Evaluating a
generator therefore only needs the judge and the generator's motion for each window.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .scoring import interval, ser, winrate

DATASETS = ("grw", "seamless", "beat2")
DEFAULT = Path(__file__).resolve().parents[1] / "data/benchmark/benchmark.json.gz"


def load(path=DEFAULT) -> dict:
    with gzip.open(path, "rt") as f:
        b = json.load(f)
    b["mean_pose"] = {k: np.asarray(v, np.float64) for k, v in b["mean_pose"].items()}
    return b


def jobs_for(bench: dict, windows: list[dict], rows: list[int]):
    """Scoring jobs (one per window and scored word): the generator clip on the word's sentence and its 40 foils."""
    S = bench["sentences"]; texts, tix, jobs, keys = [], {}, [], []
    for w, r in zip(windows, rows):
        for k, c in enumerate(w["candidates"]):
            cols = []
            for s in [c["sentence"]] + c["foils"]:
                if s not in tix:
                    tix[s] = len(texts); texts.append(S[s])
                cols.append(tix[s])
            jobs.append(([r], cols, [c["time"]])); keys.append((w["id"], k))
    return texts, jobs, keys


def window_values(windows, adj: dict) -> dict:
    """{window id: wordwise win rate}: mean over the window's timed words of the win rate against that word's refs."""
    out = {}
    for w in windows:
        v = [winrate(adj[(w["id"], k)], c["ref_scores"]) for k, c in enumerate(w["candidates"])
             if c["time"] is not None and (w["id"], k) in adj]
        if v:
            out[w["id"]] = float(np.mean(v))
    return out


def per_word(bench, values: dict, dataset: str) -> dict[str, float]:
    by = defaultdict(list)
    for w in bench["windows"]:
        if w["dataset"] == dataset and w["id"] in values and values[w["id"]] is not None:
            by[w["word"]].append(values[w["id"]])
    return {k: float(np.mean(v)) for k, v in by.items()}


def floor_values(bench, kind: str) -> dict:
    return {w["id"]: (w["floors"][kind] or {}).get("wordwise") for w in bench["windows"] if w["floors"].get(kind)}


def summarize(bench, values: dict, B: int = 2000, seed: int = 34) -> dict:
    """Dataset win rates and SER with word-bootstrap intervals; OOD = mean of GRW and Seamless; differences to floors.

    Bootstrap draws follow the paper: one generator (seed 34), B draws per dataset in the order GRW, Seamless, BEAT2,
    each over the dataset's full list of marked words, so all systems share the same draws."""
    words = {d: sorted({w["word"] for w in bench["windows"] if w["dataset"] == d}) for d in DATASETS}
    rng = np.random.default_rng(seed)
    draws = {d: [rng.integers(0, len(words[d]), len(words[d])) for _ in range(B)] for d in DATASETS}
    rows = {"system": values, "other_word": floor_values(bench, "other_word"), "no_gesture": floor_values(bench, "no_gesture")}
    mat = {(d, r): np.array([per_word(bench, v, d).get(x, np.nan) for x in words[d]]) for d in DATASETS for r, v in rows.items()}
    boot = lambda v, d: np.array([np.nanmean(v[ix]) for ix in draws[d]])
    res = {"datasets": {}, "minus_floor": {}}
    bs = {d: boot(mat[(d, "system")], d) for d in DATASETS}
    for d in DATASETS:
        pt = float(np.nanmean(mat[(d, "system")]))
        lo, hi = interval(bs[d])
        res["datasets"][d] = {"winrate": [pt, lo, hi], "ser": [float(ser(x)) for x in (pt, lo, hi)],
                              "n_windows": sum(1 for w in bench["windows"] if w["dataset"] == d and w["id"] in values),
                              "n_words": int(np.isfinite(mat[(d, "system")]).sum())}
    ood_b = (bs["grw"] + bs["seamless"]) / 2
    pt = (res["datasets"]["grw"]["winrate"][0] + res["datasets"]["seamless"]["winrate"][0]) / 2
    lo, hi = interval(ood_b)
    res["ood"] = {"winrate": [pt, lo, hi], "ser": [float(ser(x)) for x in (pt, lo, hi)]}
    for fl in ("other_word", "no_gesture"):
        dm = {d: mat[(d, "system")] - mat[(d, fl)] for d in DATASETS}
        db = {d: boot(dm[d], d) for d in DATASETS}; p0 = {d: float(np.nanmean(dm[d])) for d in DATASETS}
        res["minus_floor"][fl] = {"ood": {"diff": (p0["grw"] + p0["seamless"]) / 2,
                                          "ci95": list(interval((db["grw"] + db["seamless"]) / 2))},
                                  **{d: {"diff": p0[d], "ci95": list(interval(db[d]))} for d in DATASETS}}
    return res
