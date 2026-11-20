"""Numbers quoted in the text of Sec. "Benchmarking Gesture Generators" (and the introduction): the gap to human motion,
the floor tests, the pairwise tests, the inference-seed check and the RAG-Gesture / SemTalk checks.

    python paper/make_benchmark_text.py
"""
from __future__ import annotations

from common import load

NAMES = {"rag_gesture_retrieval": "RAG-Gesture with retrieval", "rag_gesture_no_retrieval": "RAG-Gesture without retrieval"}


def main():
    b = load("leaderboard.json"); S = b["systems"]; P = load("pair_tests.json"); sd = load("seeds.json"); gc = load("generator_checks.json")
    gens = [k for k, s in S.items() if s["kind"] == "generator"]
    nm = lambda k: NAMES.get(k, S[k]["name"])
    v = lambda k, d: S[k][d]["ser"][0]
    skip = {(x["system"], x["domain"]) for x in b["floor_marks_not_robust"]}

    print("== gap to human motion and the floors")
    for d, lab in (("ood", "out of domain"), ("beat2", "BEAT2")):
        lo, hi = min(v(g, d) for g in gens), max(v(g, d) for g in gens)
        gt = v("ground_truth", d)
        print(f"{lab}: ground truth {gt:.0f}; generators {lo:.0f} to {hi:.0f}; gap {gt - hi:.0f} to {gt - lo:.0f}; "
              f"spread between generators {hi - lo:.0f}")
    print(f"floors out of domain: other-word {v('other_word', 'ood'):.0f}, no-gesture {v('no_gesture', 'ood'):.0f}")
    print(f"generators x datasets: {len(gens) - 1} generators ({len(gens)} rows), "
          f"{sum(S['ground_truth'][d]['n_windows'] for d in ('grw', 'seamless', 'beat2')):,} samples")

    print("\n== generator minus floor, out of domain (Bonferroni over the generator rows)")
    order = sorted(gens, key=lambda g: -v(g, "ood"))
    for fl in ("other_word", "no_gesture"):
        sig = [g for g in order if S[g]["minus_floor"][fl]["ood"]["ci_bonf"][0] > 0]
        txt = ", ".join(f"{nm(g)} ({S[g]['minus_floor'][fl]['ood']['diff']:+.3f})"
                        + (" [not robust over seeds]" if (g, "ood") in skip else "") for g in sig) or "none"
        print(f"significantly above the {fl.replace('_', '-')} floor: {txt}")
    top = order[0]
    print(f"{nm(top)} minus the no-gesture floor: {S[top]['minus_floor']['no_gesture']['ood']['diff']:+.3f}")
    below = [nm(g) for g in gens if S[g]["minus_floor"]["no_gesture"]["beat2"]["ci_bonf"][1] < 0]
    print(f"BEAT2, significantly below the no-gesture floor: {', '.join(below)}")
    print(f"RAG-Gesture retrieval on minus off: {v('rag_gesture_retrieval', 'ood') - v('rag_gesture_no_retrieval', 'ood'):.0f} SER")
    sp = b["spearman_generator_order"]
    print(f"Spearman of the generator order between datasets: {min(sp.values()):.2f} to {max(sp.values()):.2f}")

    print("\n== RAG-Gesture coverage and SemTalk's semantic gate")
    for d, x in gc["rag_coverage"].items():
        print(f"{d:9s} word in the retrieval library: {x['n_windows_word_in_library'] / x['n_windows']:.0%} of samples; "
              f"retrieval adds {x['retrieval_on_minus_off_winrate_covered'][0]:+.3f} win rate there")
    g = gc["semtalk_gate"]
    print(f"SemTalk gate on inside meaningful gestures: {g['gate_on_inside_meaningful_spans']:.0%} vs. "
          f"{g['all_tokens_inside_meaningful_spans']:.0%} chance")

    print("\n== pairwise tests (55 pairs, Bonferroni)")
    for d, lab in (("ood", "out of domain"), ("beat2", "BEAT2")):
        p = P[d]; sep = [k for k, x in p["pairs"].items() if x["separated"]]
        print(f"{lab}: {p['n_separated']} of {p['n_pairs']} pairs separated, threshold {p['half_width_bonf_ser']:.1f} SER")
        for k in sep:
            a, c = k.split("|"); x = p["pairs"][k]
            win, lose = (a, c) if x["diff"] > 0 else (c, a)
            print(f"   {nm(win)} > {nm(lose)}")

    print("\n== inference seeds")
    G = sd["generators"]
    rnd = [k for k in gens if max(G[k]["ood_spread"], G[k]["beat2_spread"]) > 0]
    for d in ("ood", "beat2"):
        sp_ = [G[k][f"{d}_spread"] for k in rnd]
        print(f"{d}: SER changes by {min(sp_):.0f} to {max(sp_):.0f} points (generators with random sampling: {len(rnd)})")
    print(f"Spearman, seed 0 vs 3-seed mean: out of domain {sd['spearman_vs_seed0']['ood_s0_vs_mean']:.2f}, "
          f"BEAT2 {sd['spearman_vs_seed0']['beat2_s0_vs_mean']:.2f}")
    m = sd["pairs"]["mean"]
    print(f"3-seed mean: {m['n_separated']} pairs separated, threshold {sd['pairs']['0']['half_width_ser']:.1f} -> {m['half_width_ser']:.1f} SER")
    above = [nm(k) for k in gens if any(x == "above" for x in G[k].get("no_gesture_floor_ood_by_seed", []))]
    ow = {nm(k): G[k]["other_word_floor_ood_by_seed"] for k in gens if "above" in G[k].get("other_word_floor_ood_by_seed", [])}
    print(f"above the no-gesture floor out of domain at any seed: {', '.join(above) or 'none'}")
    print(f"above the other-word floor out of domain, per seed: {ow}")

    print("\n== teaser rank")
    rank = 1 + sorted(gens, key=lambda g: -v(g, "ood")).index("gesturelsm")
    print(f"GestureLSM ranks {rank} of {len(gens)} (out of domain)")


if __name__ == "__main__":
    main()
