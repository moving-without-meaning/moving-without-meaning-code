"""Evaluate a gesture generator on the SER benchmark.

    python -m mwm.evaluate --outputs outputs/my_generator --name my_generator

`--outputs` holds one motion file per benchmark window, named ``<window id>.npz`` (e.g. ``grw-v2-000054.npz``,
``seam-0000.npz``, ``b2-0000.npz``), generated from that window's 8-s input audio (``python -m mwm.data.generator_inputs``).
Prints the win rate and SER per dataset and out of domain, and writes ``<results>/<name>.json``.

Steps: every clip is cut to its scored 4 s and turned into judge features; per dataset, the generator's mean pose is
shifted onto the human references' mean pose (rotation channels only); every scored word of the window is scored on its
sentence and its 40 unrelated sentences; the adjusted score is compared with the human references of that word.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import benchmark as BM
from .adapters import load_generated
from .features import Normalizer, center, mean_pose
from .judge import Ensemble, adjusted

PKG = Path(__file__).resolve().parents[1]


def evaluate(outputs, weights, bench_path=BM.DEFAULT, normalization=PKG / "data/normalization.npz", device="cuda",
             datasets=BM.DATASETS, max_missing=0.02, center_pose=True, verbose=True):
    bench = BM.load(bench_path)
    norm = Normalizer(normalization)
    outputs = Path(outputs)
    X, wins, missing = [], [], {}
    for d in datasets:
        ws = [w for w in bench["windows"] if w["dataset"] == d]
        xs, ok = [], []
        for w in ws:
            f = outputs / f"{w['id']}.npz"
            try:
                xs.append(load_generated(f, norm)); ok.append(w)
            except (FileNotFoundError, ValueError) as e:
                missing[w["id"]] = f"{type(e).__name__}: {e}"
        n_miss = len(ws) - len(ok)
        if n_miss > max_missing * len(ws):
            raise SystemExit(f"{d}: {n_miss} of {len(ws)} windows missing or unreadable, e.g. "
                             f"{list(missing.items())[:3]}")
        if not ok:
            continue
        xs = np.stack(xs)
        if center_pose:
            xs = center(xs, mean_pose(xs), bench["mean_pose"][d]).astype(np.float32)
        X += list(xs); wins += ok
        if verbose:
            print(f"{d}: {len(ok)} windows loaded, {n_miss} missing", flush=True)
    X = np.stack(X)
    texts, jobs, keys = BM.jobs_for(bench, wins, list(range(len(wins))))
    judge = Ensemble.from_dir(weights, device) if Path(weights).is_dir() else Ensemble([weights], device)
    pooled = judge.pooled_jobs(X, texts, jobs)
    adj = {k: float(adjusted(p)[0]) for k, p in zip(keys, pooled)}
    values = BM.window_values(wins, adj)
    res = BM.summarize(bench, values)
    res["missing"] = missing
    res["windows"] = values
    return res


def table(name, r):
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    g = lambda v: f"{v[0]:.0f} [{v[1]:.0f}, {v[2]:.0f}]"
    lines = [f"{'':10s} {'win rate':>24s} {'SER':>20s}"]
    for d in BM.DATASETS:
        lines.append(f"{d:10s} {f(r['datasets'][d]['winrate']):>24s} {g(r['datasets'][d]['ser']):>20s}")
    lines.append(f"{'OOD':10s} {f(r['ood']['winrate']):>24s} {g(r['ood']['ser']):>20s}")
    fl = r["minus_floor"]["other_word"]["ood"]
    lines.append(f"\nOOD minus the other-word floor: {fl['diff']:+.3f} [{fl['ci95'][0]:+.3f}, {fl['ci95'][1]:+.3f}]")
    return f"== {name} ==\n" + "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, help="folder with <window id>.npz motion files")
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default=str(PKG / "weights"), help="folder with judge-s*.pt (or one checkpoint)")
    ap.add_argument("--benchmark", default=str(BM.DEFAULT))
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--datasets", default=",".join(BM.DATASETS))
    ap.add_argument("--no-center", action="store_true", help="skip the mean-pose shift (not the paper protocol)")
    a = ap.parse_args(argv)
    r = evaluate(a.outputs, a.weights, a.benchmark, device=a.device, datasets=tuple(a.datasets.split(",")),
                 center_pose=not a.no_center)
    Path(a.results).mkdir(parents=True, exist_ok=True)
    out = Path(a.results) / f"{a.name}.json"
    out.write_text(json.dumps({"name": a.name, **r}, indent=1))
    print(table(a.name, r)); print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
