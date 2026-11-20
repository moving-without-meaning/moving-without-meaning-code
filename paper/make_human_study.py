"""Human-study numbers from the aggregate results (no per-rater data is released): agreement of the judge and of each
rater with the majority of the other raters, and the win rates people give to generated clips and to the ground truth.

    python paper/make_human_study.py
"""
from __future__ import annotations

from common import load

CI = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"


def main():
    h = load("human_study_summary.json"); A = h["agreement"]
    print("== agreement with the majority of two raters (pairs where they pick a side)")
    for typ, lab in (("gen_ref", "Generated clip vs. reference"), ("all", "All pairs")):
        print(f"{lab:30s} judge {CI(A[typ]['judge_vs_majority_of_two_raters'])}   third rater "
              f"{CI(A[typ]['rater_vs_majority_of_other_two'])}")
    s = h["per_generator"]["semtalk"]
    print(f"{'SemTalk vs. reference':30s} judge {CI(s['judge_vs_majority_of_two_raters'])}   third rater "
          f"{CI(s['rater_vs_majority_of_other_two'])}   ({s['n_pairs']} pairs incl. repeats)")
    print("\n== win rate against the references (people; neither/both = 0.5)")
    print(f"generated clips {CI(h['human_winrate']['generators'])}")
    print(f"ground-truth motion {CI(h['human_winrate']['ground_truth'])}")
    w = [x["human_winrate"][0] for x in h["per_generator"].values()]
    print(f"per generator {min(w):.2f} to {max(w):.2f}")


if __name__ == "__main__":
    main()
