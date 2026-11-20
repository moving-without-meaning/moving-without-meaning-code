# [Moving Without Meaning: Benchmarking Semantic Expressiveness in Co-Speech Gesture Generation](https://moving-without-meaning.github.io/moving-without-meaning/)

[![Project page](https://img.shields.io/badge/Project-Page-2f6db5)](https://moving-without-meaning.github.io/moving-without-meaning/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

Anonymous Authors

## Overview

Co-speech gesture generators are judged on how natural and how well timed their motion looks. These metrics do not
check whether a gesture shows what the speaker says. We introduce **SER**, a benchmark score for the meaning of
generated gestures. A learned judge reads the sentence with one word marked and scores, frame by frame, how well a 4-s
motion clip shows that word. A clip's score is compared with real people gesturing the same word: its win rate is the
share of these human references it beats, and SER puts the win rate on an Elo scale, where 1500 means on par with a
typical human gesture.

![SER compared with existing metrics on one sentence](assets/teaser.png)

On 2,148 sentences from three datasets (GRW, Seamless Interaction, BEAT2), human motion scores **1507** out of domain,
while ten current generators score **1247 to 1303**, close to floors of motion that does not show the word.

This repository contains the judge, the benchmark, the code to evaluate a new generator, and the code to train the
judge, prepare the data and reproduce the paper's tables and figures.

## Repository structure

```
moving-without-meaning-code/
├── mwm/                        the Python package
│   ├── features.py             SMPL-X / SMPL-H rotations -> 60 x 528 judge features
│   ├── model.py                judge: motion encoder and marked-word text encoder
│   ├── text.py                 sentence format and marked-word tokens
│   ├── judge.py                loading the judge, frame and span scores
│   ├── scoring.py              adjusted score, win rate, SER, unrelated sentences
│   ├── benchmark.py            benchmark file, aggregation, bootstrap intervals
│   ├── adapters.py             reading generator outputs
│   ├── evaluate.py             python -m mwm.evaluate (score a generator)
│   ├── data/                   dataset preparation and generator inputs
│   └── train/                  judge pretraining and training
├── data/
│   ├── benchmark/benchmark.json.gz   2,148 windows with sentences, unrelated sentences and reference scores
│   ├── manifests/              clip ids, splits and times for GRW, Seamless and BEAT2
│   ├── clips/                  the judge's training clips in the paper's order, and dev word swaps
│   └── normalization.npz       feature statistics
├── weights/                    judge-s{1..5}.pt (downloaded, see Setup)
├── configs/                    training recipes
├── paper/                      scripts and result files for every table and figure
├── scripts/                    download and convenience scripts
└── tests/
```

`results/`, `inputs/`, `outputs/` and `runs/` are created by the commands below and are not tracked.

## The benchmark

| Dataset | Source | Windows | Marked words | Role |
|---|---|---|---|---|
| GRW | YouTube videos with gesture and word annotations; motion reconstructed with Multi-HMR and HaMeR | 606 | 104 | out of domain |
| Seamless Interaction | studio motion capture (SMPL-H) of instructed gestures | 1,099 | 101 | out of domain |
| BEAT2 | motion capture (SMPL-X), the generators' training data | 443 | 28 | in domain |
| **Total** | | **2,148** | | |

Each window is 4 s of a real speaker around a marked word. A generator receives 8 s of the sentence's audio, starting
0.975 s before the window, and the judge scores the same 4 s of its output. Each scored word is compared with at least
8 human references for that word from other people. Two floors tell whether a generator shows the word at all: the
**other-word floor** (people gesturing a different word) and the **no-gesture floor** (people saying the word without a
gesture).

| | |
|---|---|
| Clip | 4 s, 15 fps, 44 upper-body and hand joints, no face or lower body |
| Score of a clip | mean of the 5 highest frame scores from 1 s before to 0.5 s after the word |
| Adjusted score | score for the sentence minus the mean over 40 sentences with unrelated words |
| Win rate | share of human references for the same word with a lower adjusted score (ties count half) |
| SER | 1500 + 400 log10(w / (1 - w)) |
| Dataset value | mean over marked words of the mean over their windows |
| Out of domain (OOD) | mean of GRW and Seamless |

## Setup

```bash
# 1. Environment (Python 3.12, CUDA 12.8 build of PyTorch)
git clone <this repo> moving-without-meaning-code && cd moving-without-meaning-code
conda env create -f environment.yml
conda activate mwm

# 2. Judge weights (5 models, 141 MB each) from the GitHub release
bash scripts/download_weights.sh          # -> weights/judge-s1.pt ... judge-s5.pt

# 3. Check the installation
pytest -q tests/test_core.py
```

The judge also downloads T5-base (revision `a9723ea7`) from the Hugging Face Hub on first use. Scoring the full
benchmark takes about two minutes on one GPU.

## Data

The release ships only ids and metadata (`data/manifests/*.jsonl.gz`): no video, audio, motion or body-model files.
Everything else is downloaded from the original sources and rebuilt with `mwm.data`. Evaluating a generator only needs
the generator inputs (step 1); rebuilding the judge's training data or the benchmark references needs the full
pipelines (step 2).

| Source | What | Licence / terms | Size |
|---|---|---|---|
| [GRW](https://github.com/Sindhu-Hegde/grw) | annotation CSVs, clips fetched from YouTube by id | annotations Apache-2.0; videos belong to their owners, we ship YouTube ids and times only | about 3 GB for the 606 benchmark clips; about 155 GB for all 23,637 clips |
| [Seamless Interaction](https://github.com/facebookresearch/seamless_interaction) | SMPL-H arrays and word transcripts of 2,887 tracks; audio of the 343 benchmark tracks | CC BY-NC 4.0 | about 13 GB motion + 6.3 GB audio |
| [BEAT2](https://huggingface.co/datasets/H-Liu1997/BEAT2) | `beat_english_v2.0.0/{smplxflame_30,textgrid,wave16k,sem,train_test_split.csv}` | see the dataset card | about 15 GB |
| [SMPL-X](https://smpl-x.is.tue.mpg.de) | `SMPLX_NEUTRAL_2020.npz` (GRW reconstruction only) | registration required, not redistributable | small |
| [Multi-HMR](https://github.com/naver/multi-hmr) @ `651fb41`, DINOv2 @ `e1277af` | `multiHMR_672_L.pt` | non-commercial (CC BY-NC-SA 4.0) | about 1.3 GB |
| [HaMeR](https://github.com/geopavlakos/hamer) @ `3a01849` | checkpoints and ViTPose | MIT; needs MANO (registration, not redistributable) | about 6 GB |

Tools: ffmpeg, yt-dlp (with a JavaScript runtime such as deno), openai-whisper, Montreal Forced Aligner 3.4.2 with
`english_us_arpa`. Install the Python extras with `pip install -e ".[data]"`; set `MWM_FFMPEG_DIR` if ffmpeg is not on
`PATH`.

### 1. Generator inputs

```bash
# Seamless: motion, transcripts, and the audio of the benchmark tracks
python -m mwm.data.seamless download --root SEAMLESS --audio
# BEAT2
git lfs install && git clone https://huggingface.co/datasets/H-Liu1997/BEAT2
# GRW: the 606 benchmark source clips
git clone https://github.com/Sindhu-Hegde/grw
python -m mwm.data.grw download --out GRW --set benchmark          # add --cookies <file> if YouTube asks for a bot check
python -m mwm.data.grw crop     --out GRW --set benchmark --annotations grw/files
# 8 s of 16 kHz audio and a word-level TextGrid per window -> inputs/<window id>.wav, .TextGrid, items.jsonl
python -m mwm.data.generator_inputs --grw-clips GRW --seamless-root SEAMLESS --beat2-root BEAT2 --out inputs/
```

Each window gets 6 s of speech starting 0.975 s before the human clip, followed by 2 s of silence. From the same source
audio these files are sample-identical to the paper's, and the TextGrids byte-identical. GRW clips downloaded again
from YouTube are re-encoded, so their audio differs slightly in level but stays aligned; some videos may no longer be
available. GRW word times are shipped; `--grw-asr` recomputes them with whisper-tiny.en and MFA. Downloading the 606 GRW
clips takes about 3 hours at the default pause between requests.

### 2. Judge training data and benchmark references (optional)

```bash
# BEAT2: the paper's windows, then features
python -m mwm.data.beat2 windows  --beat2-root BEAT2 --out beat2_windows.jsonl.gz
python -m mwm.data.beat2 features --beat2-root BEAT2 --out features/beat2
# Seamless
python -m mwm.data.seamless windows --root SEAMLESS --out features/seamless
# GRW (all clips, or --set / --roles subsets); reconstruction and hands need a GPU
python -m mwm.data.grw download    --out GRW
python -m mwm.data.grw crop        --out GRW --annotations grw/files
python -m mwm.data.grw reconstruct --out GRW --multihmr multi-hmr --dinov2 dinov2 --ckpt-dir ckpts --smplx-dir models --gpu 0
python -m mwm.data.grw hands       --out GRW --hamer hamer --smplx-dir models --gpu 0
python -m mwm.data.grw features    --out GRW
```

BEAT2 and Seamless clips rebuild exactly, down to the 60 x 528 features (the Seamless dyad list and 90 hand-reviewed
clips are shipped rather than redrawn). The GRW clip list, roles and text cannot be rebuilt from public data (videos
disappear and the list grew over several rounds), so every GRW step reads `data/manifests/grw_clips.jsonl.gz`. Given
the same reconstructions, GRW features are bit-identical to the paper's; videos downloaded again give close but not
identical motion. Multi-HMR and HaMeR take tens of GPU-seconds per clip: about 10 GPU-hours for the benchmark clips and
a few hundred for all clips.

## Evaluate your generator

### 1. Build the generator inputs

Follow [Data, step 1](#1-generator-inputs). It writes `inputs/<window id>.wav` and `.TextGrid` for all 2,148
windows.

### 2. Run your generator

Generate motion for every `inputs/<window id>.wav` (with its TextGrid, if your generator uses text) and save it as
`outputs/<name>/<window id>.npz`, either in the SMPL-X format of BEAT2 (`poses`: T x 165 axis-angle,
`mocap_frame_rate`) or as SMPL-H arrays (`global_orient`, `body_pose`, `left_hand_pose`, `right_hand_pose` and a frame
rate). Only joint rotations are used. The output must cover the first 4.975 s of the audio.

### 3. Score it

```bash
python -m mwm.evaluate --outputs outputs/<name> --name <name>
```

This prints the win rate and SER with 95% intervals for each dataset and out of domain, and the difference to the
other-word floor, and writes `results/<name>.json`. Before scoring, the generator's mean pose is shifted onto the mean
pose of the human references of each dataset (rotation channels only), which removes rest-pose conventions such as flat
versus relaxed hands without changing the motion.

| System | SER out of domain | SER in domain (BEAT2) |
|---|---|---|
| Ground-truth motion | 1507 [1499, 1514] | 1473 |
| RAG-Gesture (with retrieval) | 1303 [1279, 1323] | 1422 |
| SemTalk | 1287 [1265, 1309] | 1343 |
| MambaTalk | 1282 [1256, 1306] | 1362 |
| SynTalker | 1281 [1257, 1304] | 1343 |
| *No-gesture floor* | *1275 [1243, 1307]* | *1375* |
| DisCo | 1270 [1243, 1294] | 1350 |
| StreamTalk | 1268 [1245, 1290] | 1363 |
| RAG-Gesture (without retrieval) | 1268 [1245, 1288] | 1381 |
| GestureLSM | 1266 [1242, 1289] | 1379 |
| CaMN | 1264 [1238, 1288] | 1365 |
| EMAGE | 1261 [1235, 1285] | 1323 |
| *Other-word floor* | *1253 [1239, 1266]* | *1323* |
| MIBURI | 1247 [1226, 1266] | 1328 |

### Using the judge directly

```python
from mwm.judge import Ensemble, adjusted
judge = Ensemble.from_dir("weights")
# X: N x 60 x 528 features (mwm.features), one word time (start, end) in seconds per clip
scores = judge.pooled(X, ["target word: huge. utterance: so <target> huge </target> majority"], times)
curves = judge.frame_scores(X, sentences)          # N x sentences x 60 frame scores
```

## Reproducing results

All commands run from the repository root. Data preparation is described in [Data](#data).

### Training the judge

The released judge is five models that differ only in their seed. Training has two stages: masked-motion pretraining
of the motion encoder (shared by all five), then judge training.

```bash
# 1. Put the features from Data, step 2 into the training layout (paper order, from data/clips/*.jsonl.gz)
python -m mwm.data.assemble --features features/seamless/seamless_development.npy features/beat2/motion.npy \
    GRW/features/all.npy --out data/clips
# 2. Pretrain the motion encoder (about 3 minutes)
python -m mwm.train.pretrain --out runs/pretrain
# 3. Train one judge model, or all five seeds (about 30 minutes each)
python -m mwm.train.train_judge --seed 20260927 --out runs/judge-s1
DEVICE=cuda:0 bash scripts/train_all_seeds.sh                 # -> runs/weights/judge-s{1..5}.pt
# 4. Score a generator with your own judge
python -m mwm.evaluate --weights runs/weights --outputs outputs/<name> --name <name>
```

The command-line defaults are the paper's recipe (`configs/judge.yaml` and `configs/pretrain.yaml` describe it); the
seeds are 20260927, 20260928, 20260929, 202609210 and 202609211. Training uses only `fit` clips (Seamless 10,276; GRW
11,785 plus 5,483 without a gesture for the word; BEAT2 12,424) and selects the epoch on the Seamless and GRW `dev`
clips; test clips are never read. `data/clips/dev_swaps.jsonl.gz` holds LLM word swaps of the dev clips, which
checkpoint selection uses as extra negatives.

| | |
|---|---|
| Batch | 192 gestured clips spread over the three datasets, plus 48 GRW clips without a gesture for the word |
| Augmentation | left-right mirror (p 0.5, never for side words such as "left"), Gaussian noise 0.05, frame masking 0.15 |
| Loss | contrastive (clip to sentence + 0.5 x sentence to clip), per-dataset yes/no sigmoid, cross-dataset matches (1 same-word and 7 other-word sentences) |
| Optimiser | AdamW; learning rate 1e-4 motion encoder, 2e-4 text heads, 2e-5 top 4 T5 blocks; 300 warm-up steps, cosine over 6,000 steps; gradient clipping 1.0 |
| Selection | single-pair dev balanced accuracy at one shared threshold; best epoch kept, patience 8 |

| Seed | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Dev balanced accuracy | .789 | .785 | .791 | .783 | .785 |
| Best epoch | 27 | 20 | 29 | 22 | 25 |

With the paper's software (`environment.yml`) and data, seed 1 reproduces the released checkpoint exactly, and
pretraining reproduces the released encoder initialisation. Other GPUs or library versions may differ in the last
digits. Judge training takes about 45 s per epoch on one 96 GB GPU (17 GB peak memory), 2.5 hours for all five seeds.


### Paper tables and figures

Every table and figure of the main text is rebuilt from the result files in `paper/results/` (CPU only; no judge
weights or motion data needed):

```bash
python paper/make_rank.py               # Fig. ranking          -> paper/out/rank.pdf
python paper/make_degradation.py        # Fig. controlled edits -> paper/out/degradation.pdf
python paper/make_scorer_accuracy.py    # Tab. matching and detection accuracy (LaTeX rows)
python paper/make_ablation.py           # Tab. judge ablation (LaTeX rows)
python paper/make_benchmark_table.py    # Tab. benchmark per dataset (from data/benchmark/benchmark.json.gz)
python paper/make_benchmark_text.py     # numbers quoted in the benchmarking section
python paper/make_teaser_numbers.py     # Fig. 1 metrics
python paper/make_human_study.py        # human-study agreement (aggregate)
```

To place your own generator in the ranking figure:

```bash
python -m mwm.evaluate --outputs outputs/my_generator --name my_generator
python paper/make_leaderboard_from_eval.py --eval results
python paper/make_rank.py --leaderboard paper/out/leaderboard.json --name rank_mine
```

`python paper/make_leaderboard_from_eval.py --self-test` checks an installation against the paper's floor rows. See
[`paper/README.md`](paper/README.md) for the file list and the few numbers that cannot be rebuilt from released files.

Scoring the paper's generator outputs with `python -m mwm.evaluate` reproduces the leaderboard within 0.3 SER (BEAT2
and Seamless to the fourth decimal of the win rate). The small GRW difference comes from the mean-pose shift: the paper
computed each generator's mean pose over all 697 GRW sentences it generated, `mwm.evaluate` over the 606 benchmark
windows.

## Citation

```bibtex
@inproceedings{anonymous2026moving,
  title     = {Moving Without Meaning: Benchmarking Semantic Expressiveness in Co-Speech Gesture Generation},
  author    = {Anonymous Authors},
  booktitle = {Under review},
  year      = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The benchmark file and manifests contain ids, times, sentences
and scores derived from GRW, Seamless Interaction and BEAT2; please cite these datasets and follow their terms. No
video, audio or motion of the datasets is redistributed. Motion reconstruction uses Multi-HMR (non-commercial licence)
and HaMeR, which requires the MANO model; SMPL-X and MANO model files must be obtained from their authors.
