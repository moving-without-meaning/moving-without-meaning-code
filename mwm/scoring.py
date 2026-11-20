"""From judge scores to win rates and SER.

* adjusted score: the clip's score for its sentence minus the mean of its scores for 40 unrelated sentences (other
  words whose meaning is far from the marked word). This removes how "gesture-like" a clip is in general.
* win rate: the share of human references for the same word that the clip beats (ties count half). The references are
  scored on the sample's own sentence, each within the span around its own word.
* SER = 1500 + 400 log10(w / (1 - w)), the Elo scale: a system with SER 1500 is on par with the references.

Aggregation: a window's value is the mean over its scored words (the marked word and the other benchmark words in its
sentence that have enough references); a dataset's value is the mean over marked words of the mean over that word's
windows; out-of-domain (OOD) is the mean of the GRW and Seamless values. Confidence intervals resample marked words.
"""
from __future__ import annotations

import hashlib

import numpy as np

N_FOILS = 40
TAU = 0.21001435            # foil words must have all-mpnet-base-v2 cosine below this with the marked word


def winrate(x: float, refs) -> float:
    refs = np.asarray(refs, dtype=np.float64)
    return float(((x > refs).sum() + 0.5 * (x == refs).sum()) / len(refs))


def ser(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 1e-6, 1 - 1e-6)
    return 1500 + 400 * np.log10(w / (1 - w))


def sentence_seed(sentence: str) -> int:
    return int(hashlib.sha1(sentence.encode()).hexdigest()[:8], 16)


def sample_foils(sentence: str, word: str, pool_sentences, pool_words, similarity, tau: float = TAU,
                 n: int = N_FOILS) -> list[str]:
    """40 unrelated sentences for `sentence` (marked word `word`).

    Candidates are pool sentences whose marked word differs from `word` and has similarity(word, other) < tau; the draw
    is seeded by the sentence text, so every scorer sees the same unrelated sentences."""
    pool_words = np.asarray(pool_words)
    sims = np.asarray(similarity(word, list(pool_words)), dtype=np.float64)
    cand = np.flatnonzero((pool_words != word) & (sims < tau))
    pick = np.random.default_rng(sentence_seed(sentence)).choice(cand, n, replace=False)
    return [pool_sentences[i] for i in pick]


class WordSimilarity:
    """Cosine of all-mpnet-base-v2 mean-pooled embeddings of the bare, lower-cased words."""

    MODEL = "sentence-transformers/all-mpnet-base-v2"

    def __init__(self, device="cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.MODEL)
        self.mod = AutoModel.from_pretrained(self.MODEL).eval().to(device)
        self.device, self.cache, self.torch = device, {}, torch

    def embed(self, words):
        todo = [w for w in dict.fromkeys(words) if w not in self.cache]
        if todo:
            with self.torch.no_grad():
                b = self.tok([w.lower() for w in todo], padding=True, truncation=True, max_length=384,
                             return_tensors="pt").to(self.device)
                h = self.mod(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                e = self.torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), p=2, dim=1)
            for w, v in zip(todo, e.cpu().numpy().astype(np.float64)):
                self.cache[w] = v
        return np.stack([self.cache[w] for w in words])

    def __call__(self, word, others):
        return self.embed(list(others)) @ self.embed([word])[0]


# ----------------------------------------------------------------------------- aggregation
def dataset_value(windows: list[dict], key: str = "value") -> tuple[float, dict]:
    """Mean over marked words of the mean over that word's windows. Returns (value, per-word means)."""
    by = {}
    for w in windows:
        v = w.get(key)
        if v is not None and np.isfinite(v):
            by.setdefault(w["word"], []).append(v)
    per_word = {k: float(np.mean(v)) for k, v in by.items()}
    return (float(np.mean(list(per_word.values()))) if per_word else float("nan")), per_word


def bootstrap_words(per_word_by_dataset: dict[str, dict[str, float]], B: int = 2000, seed: int = 34,
                    datasets=("grw", "seamless", "beat2")):
    """Resample marked words within each dataset (one shared generator, datasets drawn in a fixed order).

    Returns {dataset: B values} for every dataset in `datasets` present in the input. Pass the per-word means of the
    system being evaluated; to compare systems on the same draws, call with the same word lists and seed."""
    rng = np.random.default_rng(seed)
    out = {d: np.zeros(B) for d in datasets if d in per_word_by_dataset}
    words = {d: sorted(per_word_by_dataset[d]) for d in out}
    for b in range(B):
        for d in out:
            ws = words[d]
            idx = rng.integers(0, len(ws), len(ws))
            out[d][b] = np.mean([per_word_by_dataset[d][ws[i]] for i in idx])
    return out


def interval(samples, lo: float = 2.5, hi: float = 97.5):
    return float(np.percentile(samples, lo)), float(np.percentile(samples, hi))
