"""Numbers of the teaser figure (GRW sample with the marked word "huge"): FGD, beat consistency and diversity on this
sample alone, and each clip's SER from its win rate against the references for the word. The rendered frames and the
score curves of the figure are not part of the release.

    python paper/make_teaser_numbers.py
"""
from __future__ import annotations

from common import load, ser

COLS = (("gesturelsm", "GestureLSM"), ("mambatalk", "MambaTalk"), ("miburi", "MIBURI"), ("emage", "EMAGE"))


def main():
    t = load("teaser.json"); C = t["clips"]
    print(f"sample {t['window']}, marked word '{t['word']}'")
    print(f"{'':20s}" + "".join(f"{n:>12s}" for _, n in COLS))
    for key, lab, fmt, better in (("fgd", "FGD", "{:.2f}", min), ("beat_consistency", "Beat consistency", "{:.2f}", max),
                                  ("diversity", "Diversity", "{:.2f}", max)):
        vals = [round(C[k][key], 2) for k, _ in COLS]
        best = better(vals)
        print(f"{lab:20s}" + "".join(f"{(fmt.format(v) + ('*' if v == best else '')):>12s}" for v in vals))
    print(f"{'SER':20s}" + "".join(f"{ser(C[k]['winrate']):>12.0f}" for k, _ in COLS))
    print(f"{'references beaten':20s}" + "".join(f"{C[k]['references_beaten']:>9d}/{C[k]['n_references']}" for k, _ in COLS))
    print("* = best of the four (bold in the figure)")
    print(f"ground-truth motion of this sample: SER {ser(C['ground_truth']['winrate']):.0f}, FGD {C['ground_truth']['fgd']:.2f}")


if __name__ == "__main__":
    main()
