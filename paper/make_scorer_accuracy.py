"""Tab. "Matching and detection on held-out human motion" (judge vs. existing scorers) as LaTeX rows, plus the numbers
the text quotes from it (judge accuracy, the range of the other scorers, vision-language models, unseen words).

    python paper/make_scorer_accuracy.py
"""
from __future__ import annotations

from common import f3, load, pct

ROWS = [("fgd_features", r"FGD features~\cite{yoon_speech_2020}"), ("kinematics", "Kinematics"),
        ("clip", r"CLIP ViT-L/14~\cite{radford_learning_2021}$^\dagger$"), ("xclip", r"X-CLIP~\cite{ni_expanding_2022}$^\dagger$"),
        ("tmr_released", r"TMR~\cite{petrovich_tmr_2023}, released"), ("tmr_retrained_scratch", r"\quad retrained from scratch"),
        ("tmr_retrained_finetuned", r"\quad retrained, fine-tuned"), ("judge", "Judge (ours)")]
COLS = [(d, c) for d in ("grw", "seamless", "beat2") for c in ("benchmark", "matching", "detection")]


def main():
    r = load("scorer_accuracy.json"); S = r["scorers"]; n = r["counts"]
    best = {(d, c): max(round(S[k][d][c][0], 3) for k, _ in ROWS) for d, c in COLS}
    print("% header: " + " & ".join(f"{n[d]['words']} words, {n[d]['queries']:,} queries, {n[d]['samples']:,} samples"
                                    for d in ("grw", "seamless", "beat2")))
    for k, label in ROWS:
        cells = []
        for d, c in COLS:
            x = round(S[k][d][c][0], 3)
            cells.append(f"\\textbf{{{x:.3f}}}" if x == best[(d, c)] else f"{x:.3f}")
        print(f"{label} & " + " & ".join(cells) + r" \\")
        if k == "tmr_retrained_finetuned":
            print(r"\midrule")
    print("% caption: benchmark samples cover " + ", ".join(str(n[d]["benchmark_words"]) for d in ("grw", "seamless", "beat2")) + " words")

    J = S["judge"]
    print("\n== text")
    print("judge matching, benchmark samples: " + ", ".join(pct(J[d]["benchmark"][0]) for d in ("grw", "seamless", "beat2")))
    print("judge matching, all test words:    " + ", ".join(pct(J[d]["matching"][0]) for d in ("grw", "seamless", "beat2")))
    print("judge detection, all test words:   " + ", ".join(pct(J[d]["detection"][0]) for d in ("grw", "seamless", "beat2")))
    tmr = [S["tmr_released"][d]["matching"][0] for d in ("grw", "seamless", "beat2")]
    print(f"released TMR matching: {f3(min(tmr))} to {f3(max(tmr))}")
    oth = [S[k][d]["matching"][0] for k in ("fgd_features", "kinematics", "clip", "xclip") for d in ("grw", "seamless", "beat2")]
    print(f"FGD features, kinematics, CLIP, X-CLIP matching: {f3(min(oth))} to {f3(max(oth))}")
    a, b = S["tmr_released"]["grw"]["matching"][0], S["tmr_retrained_scratch"]["grw"]["matching"][0]
    print(f"TMR retrained on GRW: {f3(a)} -> {f3(b)}, {100 * (J['grw']['matching'][0] - b):.0f} pp below the judge")
    v = r["vision_language_models_grw_matching"]
    print(f"Qwen2-VL zero-shot {f3(v['qwen2_vl_7b']['zero_shot'][0])}, Qwen3.8 zero-shot {f3(v['qwen3_8_27b']['zero_shot'][0])}, "
          f"few-shot at most {f3(max(x['few_shot_same_word'][0] for x in v.values()))}")
    u = r["unseen_grw_words"]
    print(f"{u['n_words']} GRW words removed from training: {pct(u['matching_judge_without_these_words'][0])} "
          f"vs. {pct(u['matching_judge_trained_on_them'][0])} when trained on them")


if __name__ == "__main__":
    main()
