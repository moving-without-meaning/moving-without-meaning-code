"""Tab. "Ablation of the judge" as LaTeX rows (3 seeds per arm), plus the numbers the ablation text quotes.

    python paper/make_ablation.py
"""
from __future__ import annotations

from common import load

ARMS = ("full", "no_sigmoid_loss", "no_contrastive_loss", "no_cross_dataset_matches", "no_same_dataset_negatives")
COLS = ("grw_matching", "grw_detection", "seamless_matching", "beat2_matching", "yes_no_balanced_accuracy")
CI = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def main():
    r = load("ablation.json"); A = r["arms"]
    val = lambda k, c: round(A[k][c][0] if isinstance(A[k][c], list) else A[k][c], 3)
    best = {c: max(val(k, c) for k in ARMS) for c in COLS}
    for k in ARMS:
        cells = [f"\\textbf{{{val(k, c):.3f}}}" if val(k, c) == best[c] else f"{val(k, c):.3f}" for c in COLS]
        print(f"{A[k]['name']} & " + " & ".join(cells) + r" \\")

    print("\n== text")
    p = r["paired_grw"]
    c = p["full_minus_no_sigmoid_loss"]["ref_vs_other"]["diff"]
    y = p["full_minus_no_contrastive_loss"]["ref_vs_other"]["diff"]
    print(f"both losses minus contrastive alone (GRW matching): {CI(c)}")
    print(f"sigmoid alone minus both losses (GRW matching):     {CI([-y[0], -y[2], -y[1]])}")
    print("yes/no balanced accuracy: both {:.3f}, contrastive alone {:.3f}, sigmoid alone {:.3f}".format(
        *(A[k]["yes_no_balanced_accuracy"] for k in ARMS[:3])))
    gaps, above = [], []
    for k in ARMS:
        o = A[k]["benchmark"]["ood_ser"]
        gens = [g for g in o if g not in ("ground_truth", "other_word", "no_gesture")]
        gaps.append(o["ground_truth"][0] - max(o[g][0] for g in gens))
        above += [(k, g) for g, x in A[k]["benchmark"]["minus_no_gesture_floor_ood"].items() if x["ci_bonf"][0] > 0]
        print(f"{A[k]['name']:28s} ground truth minus best generator: {gaps[-1]:.0f} SER")
    print(f"losses only (first three rows): {min(gaps[:3]):.0f} to {max(gaps[:3]):.0f} SER; "
          f"generators above the no-gesture floor in any arm: {above or 'none'}")
    print(f"GRW matching without vs. with the cross-dataset terms: {val('no_cross_dataset_matches', 'grw_matching'):.3f} / "
          f"{val('no_same_dataset_negatives', 'grw_matching'):.3f} -> {val('full', 'grw_matching'):.3f}")


if __name__ == "__main__":
    main()
