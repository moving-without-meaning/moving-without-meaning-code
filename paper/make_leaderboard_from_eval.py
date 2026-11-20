"""Add generators evaluated with `python -m mwm.evaluate` to the paper's leaderboard, so they appear in the ranking figure.

    python -m mwm.evaluate --outputs outputs/my_generator --name my_generator          # -> results/my_generator.json
    python paper/make_leaderboard_from_eval.py --eval results                          # -> paper/out/leaderboard.json
    python paper/make_rank.py --leaderboard paper/out/leaderboard.json --name rank_mine

Every ``*.json`` in --eval is added as a generator row (a file named like a paper row replaces that row). The paper rows,
the ground-truth motion and the floors come from paper/results/leaderboard.json. For each added row the win rates, SER and
the differences to the floors are recomputed from its per-window values with the benchmark's word bootstrap (the same
draws as the paper). The floor test is Bonferroni-corrected over all generator rows of the new board. The 55-pair test
needs per-seed judge scores, so added rows get no dagger mark.

    python paper/make_leaderboard_from_eval.py --self-test

checks the installation: it scores the two floors stored in the benchmark file as if they were generators and compares
them with the paper's floor rows.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mwm import benchmark as BM  # noqa: E402
from mwm.scoring import ser  # noqa: E402

from common import RESULTS, load, out_dir  # noqa: E402


def floor_tests(bench: dict, values: dict, n_rows: int, B: int = 2000, seed: int = 34) -> dict:
    """System minus each floor, paired on the same resampled words; 95% and Bonferroni (n_rows) intervals."""
    q = 100 * 0.05 / n_rows / 2
    words = {d: sorted({w["word"] for w in bench["windows"] if w["dataset"] == d}) for d in BM.DATASETS}
    rng = np.random.default_rng(seed)
    draws = {d: [rng.integers(0, len(words[d]), len(words[d])) for _ in range(B)] for d in BM.DATASETS}
    vec = lambda v, d: np.array([BM.per_word(bench, v, d).get(x, np.nan) for x in words[d]])
    out = {}
    for fl in ("other_word", "no_gesture"):
        fv = BM.floor_values(bench, fl)
        dm = {d: vec(values, d) - vec(fv, d) for d in BM.DATASETS}
        boot = {d: np.array([np.nanmean(dm[d][ix]) for ix in draws[d]]) for d in BM.DATASETS}
        pt = {d: float(np.nanmean(dm[d])) for d in BM.DATASETS}
        res = {"ood": ((pt["grw"] + pt["seamless"]) / 2, (boot["grw"] + boot["seamless"]) / 2)}
        res.update({d: (pt[d], boot[d]) for d in BM.DATASETS})
        out[fl] = {k: {"diff": p, "ci95": list(map(float, np.percentile(b, [2.5, 97.5]))),
                       "ci_bonf": list(map(float, np.percentile(b, [q, 100 - q])))} for k, (p, b) in res.items()}
    return out


def row(bench: dict, values: dict, name: str, n_rows: int) -> dict:
    """A leaderboard row from {window id: win rate}."""
    values = {k: v for k, v in values.items() if v is not None}
    r = BM.summarize(bench, values)
    s = {"name": name, "kind": "generator"}
    for d in BM.DATASETS:
        x = r["datasets"][d]
        s[d] = {"winrate": x["winrate"], "ser": x["ser"], "n_windows": x["n_windows"], "n_words": x["n_words"]}
    s["ood"] = {"winrate": r["ood"]["winrate"], "ser": r["ood"]["ser"]}
    all3 = np.mean([r["datasets"][d]["winrate"][0] for d in BM.DATASETS])
    s["all3"] = {"winrate": [float(all3)], "ser": [float(ser(all3))]}
    s["minus_floor"] = floor_tests(bench, values, n_rows)
    return s


def build(eval_dir: Path, base: dict, bench: dict) -> dict:
    board = copy.deepcopy(base)
    files = sorted(Path(eval_dir).glob("*.json"))
    if not files:
        raise SystemExit(f"no *.json in {eval_dir}")
    added = {json.loads(f.read_text()).get("name", f.stem): json.loads(f.read_text()) for f in files}
    n_rows = len({k for k, s in board["systems"].items() if s["kind"] == "generator"} | set(added))
    for name, r in added.items():
        if "windows" not in r:
            raise SystemExit(f"{name}: no per-window values; re-run python -m mwm.evaluate")
        board["systems"][name] = row(bench, r["windows"], name, n_rows)
        board["systems"][name]["source"] = "python -m mwm.evaluate"
        print(f"added {name:24s} OOD SER {board['systems'][name]['ood']['ser'][0]:.0f}  "
              f"BEAT2 SER {board['systems'][name]['beat2']['ser'][0]:.0f}")
    board["description"] += f" Rows marked source = mwm.evaluate were added locally (floor test Bonferroni over {n_rows} rows)."
    return board


def self_test(base: dict, bench: dict) -> bool:
    ok = True
    for fl in ("other_word", "no_gesture"):
        s = row(bench, BM.floor_values(bench, fl), fl, 11)
        for d in ("ood", *BM.DATASETS):
            a, b = s[d]["winrate"][0], base["systems"][fl][d]["winrate"][0]
            good = abs(a - b) < 1e-9
            ok &= good
            print(f"{fl:10s} {d:8s} win rate {a:.4f} (paper {b:.4f})  SER {ser(a):.0f}  {'ok' if good else 'MISMATCH'}")
        a, b = s["ood"]["winrate"][1:], base["systems"][fl]["ood"]["winrate"][1:]
        print(f"{fl:10s} ood 95% interval {a[0]:.4f}-{a[1]:.4f} (paper {b[0]:.4f}-{b[1]:.4f})")
    print("self-test", "passed" if ok else "FAILED")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", help="folder with result files of python -m mwm.evaluate")
    ap.add_argument("--base", default=str(RESULTS / "leaderboard.json"))
    ap.add_argument("--benchmark", default=str(BM.DEFAULT))
    ap.add_argument("--out", default=None, help="default paper/out/leaderboard.json")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    base = load(Path(a.base).name, Path(a.base).parent)
    bench = BM.load(a.benchmark)
    if a.self_test:
        sys.exit(0 if self_test(base, bench) else 1)
    if not a.eval:
        ap.error("--eval is required (or --self-test)")
    board = build(Path(a.eval), base, bench)
    out = Path(a.out) if a.out else out_dir() / "leaderboard.json"
    out.write_text(json.dumps(board, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
