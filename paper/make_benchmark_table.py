"""Tab. "The benchmark per dataset" as LaTeX rows, computed from the released benchmark file, plus the benchmark facts the
text quotes (scored words per sample, the share of "me" and "I" in BEAT2, words shared between datasets).

The "in training speech" column (share of benchmark words spoken by BEAT2 speaker 2) needs BEAT2's training transcripts
and is read from paper/results/benchmark_stats.json.

    python paper/make_benchmark_table.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mwm import benchmark as BM  # noqa: E402

from common import load  # noqa: E402

LABEL = {"grw": r"\grw", "seamless": r"\seamless", "beat2": r"\beat"}
KIND = {"grw": ("concrete, easy to depict: shapes, sizes, directions, actions", "above, circle, balance, catch, five"),
        "seamless": (r"highlighted words and phrases, incl.\ emotions and abstract ideas", "a handful of, agreement, askew, miniature"),
        "beat2": ("mostly pronouns and intensifiers", "me, you, my, very, all, not")}


def main():
    bench = BM.load()
    share = load("benchmark_stats.json")["in_training_speech_share"]
    words, stats = {}, {}
    for d in BM.DATASETS:
        ws = [w for w in bench["windows"] if w["dataset"] == d]
        per_word = Counter(w["word"] for w in ws)
        words[d] = set(per_word)
        n = np.array(list(per_word.values()))
        marked = [next(c for c in w["candidates"] if c["word"] == w["word"]) for w in ws]
        refs = np.median([len(c["ref_scores"]) for c in marked])
        scored = np.mean([sum(c["time"] is not None for c in w["candidates"]) for w in ws])
        stats[d] = (per_word, len(ws), scored)
        print(f"{LABEL[d]} & {len(per_word)} & {len(ws):,} & {np.median(n):.0f} ({n.min()}--{n.max()}) & {refs:.0f} & "
              f"{100 * share[d]:.0f}\\% & {KIND[d][0]} & {KIND[d][1]} \\\\")
    g, s, b = words["grw"], words["seamless"], words["beat2"]
    print(f"% caption: of the {len(g | s | b)} words, {len(g & s)} are shared by GRW and Seamless, {len(g & b)} by GRW and BEAT2, "
          f"{len(s & b)} by Seamless and BEAT2; in all three: {', '.join(sorted(g & s & b))}")
    print("% references per word = median over samples of the marked word's references")

    print("\n== text")
    print("scored words per sample: " + ", ".join(f"{d} {stats[d][2]:.1f}" for d in BM.DATASETS))
    pw, n, _ = stats["beat2"]
    print(f"'me' and 'I' make up {(pw['me'] + pw['i']) / n:.0%} of the BEAT2 samples")
    print(f"benchmark samples: {sum(stats[d][1] for d in BM.DATASETS):,}")


if __name__ == "__main__":
    main()
