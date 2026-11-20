"""Put the built features into the layout judge training reads.

    python -m mwm.data.assemble --features features/seamless/seamless_development.npy features/beat2/motion.npy \
        GRW/features/all.npy --out data/clips

The paper's training clips, in the paper's order, are listed in ``data/clips/<dataset>.jsonl.gz`` (shipped). Each
``--features`` array comes from a preparation step (``mwm.data.seamless windows``, ``mwm.data.beat2 features``,
``mwm.data.grw features``) and has its row ids next to it (``<name>.jsonl`` or ``manifest.jsonl``). This writes
``<out>/<dataset>/motion.npy`` and ``manifest.jsonl`` in the shipped order, and ``<out>/dev_swaps.jsonl``.

Clips whose features are missing (for example GRW videos that are no longer online) are left out with a warning;
training then still runs, but its batches no longer match the paper's.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read_jsonl, write_jsonl

DATASETS = ("seamless", "grw", "beat2")
PKG = Path(__file__).resolve().parents[2]


def _ids_for(npy: Path) -> list[str]:
    for cand in (npy.with_suffix(".jsonl"), npy.parent / "manifest.jsonl"):
        if cand.is_file():
            return [r["id"] for r in read_jsonl(cand)]
    raise FileNotFoundError(f"no row ids next to {npy} (expected {npy.with_suffix('.jsonl').name} or manifest.jsonl)")


def assemble(features: list[Path], out: Path, lists: Path = PKG / "data/clips") -> dict:
    index = {}
    arrays = []
    for f in features:
        X = np.load(f, mmap_mode="r"); ids = _ids_for(f)
        if len(ids) != len(X):
            raise ValueError(f"{f}: {len(X)} rows but {len(ids)} ids")
        arrays.append(X)
        for i, k in enumerate(ids):
            index[k] = (len(arrays) - 1, i)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for d in DATASETS:
        rows = [json.loads(l) for l in gzip.open(lists / f"{d}.jsonl.gz", "rt")]
        have = [r for r in rows if r["id"] in index]
        report[d] = {"listed": len(rows), "found": len(have)}
        if not have:
            continue
        (out / d).mkdir(parents=True, exist_ok=True)
        M = np.lib.format.open_memmap(out / d / "motion.npy", "w+", np.float16, (len(have), 60, 528))
        for j, r in enumerate(have):
            a, i = index[r["id"]]
            M[j] = arrays[a][i]
        M.flush()
        write_jsonl(out / d / "manifest.jsonl", have)
        if len(have) < len(rows):
            print(f"warning: {d}: {len(rows) - len(have)} of {len(rows)} clips have no features; batches will differ "
                  f"from the paper's")
    swaps = [json.loads(l) for l in gzip.open(lists / "dev_swaps.jsonl.gz", "rt")]
    write_jsonl(out / "dev_swaps.jsonl", swaps)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=PKG / "data/clips")
    a = ap.parse_args(argv)
    for d, r in assemble(a.features, a.out).items():
        print(f"{d}: {r['found']} of {r['listed']} clips")


if __name__ == "__main__":
    main()
