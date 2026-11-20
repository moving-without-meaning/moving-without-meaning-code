"""Training clips and the batches drawn from them.

One folder per dataset under the clip root (``--clips``, default ``data/clips``)::

    <dataset>/motion.npy        N x 60 x 528 judge features (normalised, float16; see mwm.features)
    <dataset>/manifest.jsonl    one row per array row, in the same order

Manifest fields: ``id``, ``role``, ``text`` (the sentence with the marked word, e.g. ``target word: above.
utterance: ... <target> above </target> ...``), ``target`` (the marked word), ``label`` (1 = the word is gestured,
0 = it is not; only GRW has 0), ``target_time`` ([start, end] of the word in the clip, seconds) and ``group``
(video or participant). Roles: ``fit`` (training), ``dev`` (checkpoint selection), ``test`` and ``review`` (held out,
never read by training).

Optional ``dev_swaps.jsonl`` (``--swaps``): for dev clips, the sentence with the marked word replaced by an LLM, by a
word of different meaning (``different``) or by a synonym (``same``). Checkpoint selection uses the ``different``
sentences as extra negatives.

Every random draw goes through one ``numpy.random.Generator`` in a fixed order, so a seed fixes every batch.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASETS = ("seamless", "grw", "beat2")


def word_key(s: str) -> str:
    """Marked words are compared case-folded with collapsed spaces."""
    return " ".join(str(s).casefold().strip().split())


@dataclass
class Clip:
    dataset: str
    index: int                      # row in the dataset's motion array
    id: str
    role: str
    text: str
    target: str
    label: int
    target_time: list | None = None
    group: str | None = None
    swap: str | None = None         # dev only: marked word replaced by a word of different meaning
    synonym: str | None = None      # dev only: marked word replaced by a synonym


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_clips(root, datasets=DATASETS) -> tuple[list[Clip], dict[str, np.ndarray]]:
    """All clips of the given datasets (in dataset order, then array order) and their memory-mapped arrays."""
    root = Path(root)
    clips, arrays = [], {}
    for d in datasets:
        folder = root / d
        if not (folder / "manifest.jsonl").is_file():
            raise FileNotFoundError(f"{folder}/manifest.jsonl not found (see mwm/train/data.py for the layout)")
        arrays[d] = np.load(folder / "motion.npy", mmap_mode="r")
        rows = _rows(folder / "manifest.jsonl")
        if len(rows) != len(arrays[d]):
            raise ValueError(f"{d}: {len(rows)} manifest rows but {len(arrays[d])} motion rows")
        clips += [Clip(d, i, r["id"], r["role"], r["text"], word_key(r["target"]), int(r["label"]),
                       r.get("target_time"), r.get("group")) for i, r in enumerate(rows)]
    return clips, arrays


def attach_swaps(clips: list[Clip], path) -> int:
    """Add the LLM word swaps of dev clips. Returns how many clips got one (0, with a warning, if the file is absent)."""
    if path is None or not Path(path).is_file():
        print(f"note: no word-swap file ({path}); checkpoint selection runs without swap negatives and will not "
              f"match the paper's selection exactly", flush=True)
        return 0
    by_id = {c.id: c for c in clips if c.role == "dev"}
    n = 0
    for r in _rows(Path(path)):
        c = by_id.get(r["id"])
        if c is not None:
            c.swap, c.synonym = r.get("different"), r.get("same")
            n += 1
    return n


def stack(arrays: dict, clips: list[Clip]) -> np.ndarray:
    """float32 motion for a list of clips."""
    return np.stack([np.asarray(arrays[c.dataset][c.index], np.float32) for c in clips])


class Sampler:
    """Draws training batches from the fit clips.

    positives: per dataset, clips whose marked word is gestured; a step's 192 clips are split over the datasets by a
    multinomial draw and sampled without replacement within each. no_gesture: GRW clips where the word is not gestured.
    cross: for the cross-dataset term, sentences of the same word / of other words in another dataset."""

    def __init__(self, clips: list[Clip], rng: np.random.Generator, datasets=DATASETS):
        self.rng, self.datasets = rng, tuple(datasets)
        fit = [c for c in clips if c.role == "fit"]
        self.positives = {d: [c for c in fit if c.dataset == d and c.label == 1] for d in self.datasets}
        self.no_gesture_pool = [c for c in fit if c.dataset == "grw" and c.label == 0]
        self.weights = np.ones(len(self.datasets)) / len(self.datasets)
        self.by_word = defaultdict(list)                       # (dataset, word) -> training sentences
        for d in self.datasets:
            for c in self.positives[d]:
                self.by_word[(d, c.target)].append(c.text)
        self.sentences = {d: [(c.text, c.target) for c in self.positives[d]] for d in self.datasets}

    def _choice(self, pool: list, n: int, replace: bool = False) -> list:
        return [pool[i] for i in self.rng.choice(len(pool), n, replace=replace)]

    def skip_probe(self, per_dataset: int = 400, no_gesture: int = 200) -> None:
        """The paper's trainer drew a fixed train-probe set (for an overfitting check) from the batch generator before
        the first step. The probe is not needed here, but the draws are repeated so that the batches match."""
        for d in self.datasets:
            self.rng.choice(len(self.positives[d]), min(per_dataset, len(self.positives[d])), replace=False)
        self.rng.choice(len(self.no_gesture_pool), no_gesture, replace=False)

    def batch(self, size: int) -> list[Clip]:
        counts = self.rng.multinomial(size, self.weights)
        return [c for d, n in zip(self.datasets, counts)
                for c in self._choice(self.positives[d], n, len(self.positives[d]) < n)]

    def no_gesture(self, size: int) -> list[Clip]:
        return self._choice(self.no_gesture_pool, size)

    def cross(self, batch: list[Clip], k: int) -> tuple[list[int], list[list[str]]]:
        """For every clip whose word also has training sentences in another dataset: pick one such dataset, then k
        sentences of other words from it (with replacement) and one sentence of the same word (drawn last).
        Returns (batch rows, candidate sentences with the match first)."""
        rows, cand = [], []
        for i, c in enumerate(batch):
            others = [d for d in self.datasets if d != c.dataset and (d, c.target) in self.by_word]
            if not others:
                continue
            d = others[self.rng.integers(len(others))]
            same, pool, negs = self.by_word[(d, c.target)], self.sentences[d], []
            while len(negs) < k:
                text, word = pool[self.rng.integers(len(pool))]
                if word != c.target:
                    negs.append(text)
            rows.append(i)
            cand.append([same[self.rng.integers(len(same))]] + negs)
        return rows, cand
