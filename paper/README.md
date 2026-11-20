# Paper tables and figures

The scripts in this folder rebuild the tables and figures of the paper, and the numbers its text quotes, from the
result files in `results/`. They need only `numpy`, `matplotlib` and (for the benchmark table and
`make_leaderboard_from_eval.py`) the `mwm` package of this repository. No GPU, no judge weights and no motion data are
needed. Run them from the repository root:

```bash
python paper/make_rank.py
```

Figures go to `paper/out/` (PDF and a 300-dpi PNG preview). Tables are printed as LaTeX rows.

| Script | Paper item | Reads | Writes / prints |
|---|---|---|---|
| `make_rank.py` | Fig. "Benchmark ranking" | `leaderboard.json`, `pair_tests.json` | `out/rank.pdf`, `out/rank.png`, `out/rank_cites.tex` (the `\cite` overlay for `overpic`); SER per row with marks |
| `make_benchmark_text.py` | Sec. "Benchmarking Gesture Generators" text, intro and teaser rank | `leaderboard.json`, `pair_tests.json`, `seeds.json`, `generator_checks.json` | gap to human motion, floor tests, separated pairs, inference-seed check, RAG-Gesture coverage, SemTalk gate |
| `make_scorer_accuracy.py` | Tab. "Matching and detection on held-out human motion" and Sec. "Validating the Judge" text | `scorer_accuracy.json` | LaTeX rows; judge accuracy, ranges of the other scorers, vision-language models, unseen words |
| `make_degradation.py` | Fig. "SER after controlled edits" and its text | `degradation.json` | `out/degradation.pdf`, `out/degradation.png`; plotted values; blending numbers per generator |
| `make_ablation.py` | Tab. "Ablation of the judge" and Sec. "Ablation Study" text | `ablation.json` | LaTeX rows; paired loss differences, yes/no accuracy, gap to the best generator per arm |
| `make_benchmark_table.py` | Tab. "The benchmark per dataset" (appendix) and benchmark facts in the text | `../data/benchmark/benchmark.json.gz`, `benchmark_stats.json` | LaTeX rows; scored words per sample, share of "me"/"I", shared words |
| `make_teaser_numbers.py` | Fig. 1 (teaser) numbers | `teaser.json` | FGD, beat consistency, diversity and SER of the four clips |
| `make_human_study.py` | Human-study agreement and win rates (Sec. "Validating the Judge", appendix) | `human_study_summary.json` | agreement with the rater majority; people's win rates |
| `make_leaderboard_from_eval.py` | add your generator to the ranking | `mwm.evaluate` result files, `leaderboard.json`, the benchmark file | `out/leaderboard.json` |

## Adding a generator to the ranking

```bash
python -m mwm.evaluate --outputs outputs/my_generator --name my_generator     # -> results/my_generator.json
python paper/make_leaderboard_from_eval.py --eval results                     # -> paper/out/leaderboard.json
python paper/make_rank.py --leaderboard paper/out/leaderboard.json --name rank_mine
```

Each evaluated generator becomes a row next to the paper's rows. Its win rates, SER and floor differences are recomputed
from its per-window values with the paper's word bootstrap (same draws), and the floor test is Bonferroni-corrected over
all generator rows of the new board. The pairwise test (dagger marks) needs per-seed judge scores and is only available
for the paper's rows. `python paper/make_leaderboard_from_eval.py --self-test` scores the two floors stored in the
benchmark file as if they were generators and checks that they match the paper's floor rows.

## Result files

| File | Content |
|---|---|
| `leaderboard.json` | per row (11 generator rows, ground-truth motion, two floors): win rate and SER per dataset and out of domain with 95% intervals, rank interval, differences to both floors (95% and Bonferroni intervals), Spearman between datasets |
| `pair_tests.json` | 55-pair tests out of domain and on BEAT2 (difference, intervals, separated), threshold in SER |
| `seeds.json` | generators rerun with two more inference seeds: SER per seed, floor tests per seed, Spearman, pair tests |
| `scorer_accuracy.json` | matching and detection of the judge and seven other scorers; vision-language models; judge on unseen words |
| `degradation.json` | SER after scaling, time shifts, mixing; generators with blended gestures; floors |
| `ablation.json` | five judge variants (3 seeds each): accuracies, yes/no balanced accuracy, benchmark gap, paired differences |
| `benchmark_stats.json` | share of benchmark words in the training speech of the generators |
| `generator_checks.json` | RAG-Gesture retrieval coverage and gain; SemTalk semantic-gate activity |
| `teaser.json` | per-clip metrics of the teaser sample |
| `human_study_summary.json` | aggregate human-study agreement and win rates (no per-rater data) |

All intervals are `[point, 2.5%, 97.5%]` unless named otherwise. Win rates are in [0, 1];
SER = 1500 + 400 log10(w / (1 - w)).

## What is not reproduced here

* Fig. 1 (teaser) frames and score curves, Fig. "Overview of the benchmark" and Fig. "One training batch of the judge"
  (schematics and renders); only the teaser's numbers are reproduced.
* The teaser's win rates come from a judge variant trained without word descriptions, not from the released checkpoints,
  so `python -m mwm.evaluate` gives slightly different per-clip values for this sample.
* Numbers without a stored result file: the BEAT2 accuracy per gesture type (67.6% to 70.5%); the words shared between
  the training sets (160, 89, 28); the human-study Cohen's and Fleiss' kappas, the judge's win rate on the study pairs
  (0.23), the attention-check and repeat rates, and the side-preference shares (26% vs. 16%).
* The clip counts of the training splits (Tab. "Splits") describe the training data and are not shipped here.
* Appendix-only analyses (vision-language probes, round-trip control, encoder and window ablations, word curves,
  held-out-word training, reference counts) are not part of this folder.
