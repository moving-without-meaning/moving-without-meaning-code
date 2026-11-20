"""Checkpoint selection: single-pair balanced accuracy on the dev clips.

Each pair is one clip and one sentence, scored on its own (top-5 frame mean of the 4-s cosine curve):

    match       a gestured clip with its own sentence                       -> should be YES
    other       the same clip with a random dev sentence of another word    -> NO
    swap        the same clip with its LLM word swap (different meaning)    -> NO   (if a swap file is given)
    no_gesture  a clip in which the word is not gestured, own sentence      -> NO
    synonym     the same clip with a synonym swap                           -> reported only

One threshold, the same for every dataset, is chosen on a grid of 981 score quantiles to maximise the balanced accuracy
(mean of the YES rate on matches and the NO rate on non-matches); that balanced accuracy is the selection score. The
paper selects on the Seamless and GRW dev clips only.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import DATASETS, Clip, stack

NEGATIVES = ("other", "swap", "no_gesture")


def dev_pairs(clips: list[Clip], rng: np.random.Generator, datasets=DATASETS) -> list[tuple[Clip, str, str]]:
    """(clip, sentence, pair type) for every dev pair of the given datasets."""
    pairs = []
    for d in DATASETS:
        if d not in datasets:
            continue
        pos = [c for c in clips if c.role == "dev" and c.dataset == d and c.label == 1]
        neg = [c for c in clips if c.role == "dev" and c.dataset == d and c.label == 0]
        sentences = [(c.text, c.target) for c in pos]
        for c in pos:
            pairs.append((c, c.text, "match"))
            while True:
                text, target = sentences[rng.integers(len(sentences))]
                if target != c.target:
                    break
            pairs.append((c, text, "other"))
            if c.swap:
                pairs.append((c, c.swap, "swap"))
            if c.synonym:
                pairs.append((c, c.synonym, "synonym"))
        pairs += [(c, c.text, "no_gesture") for c in neg]
    return pairs


@torch.no_grad()
def score_pairs(model, embed, arrays, pairs, device, chunk: int = 512) -> np.ndarray:
    """Top-5 frame mean of each pair's cosine curve. embed(texts) -> unit sentence vectors."""
    texts = sorted({p[1] for p in pairs})
    tid = {t: i for i, t in enumerate(texts)}
    temb = embed(texts)
    out = []
    for i in range(0, len(pairs), chunk):
        part = pairs[i:i + chunk]
        tok = model.encode_motion_tokens(torch.from_numpy(stack(arrays, [p[0] for p in part])).to(device))
        t = temb[torch.tensor([tid[p[1]] for p in part], device=device)]
        out.append(torch.einsum("btd,bd->bt", tok, t).topk(5, -1).values.mean(-1).cpu().numpy())
    return np.concatenate(out)


def best_threshold(scores: np.ndarray, is_match: np.ndarray) -> float:
    grid = np.quantile(scores, np.linspace(0.01, 0.99, 981))
    bal = [(scores[is_match] >= g).mean() / 2 + (scores[~is_match] < g).mean() / 2 for g in grid]
    return float(grid[int(np.argmax(bal))])


def metrics(scores: np.ndarray, pairs) -> dict:
    """Balanced accuracy at the best shared threshold, overall and per dataset, and per-type decision rates."""
    types = np.array([p[2] for p in pairs]); data = np.array([p[0].dataset for p in pairs])
    keep = types != "synonym"
    thr = best_threshold(scores[keep], types[keep] == "match")
    yes, neg = scores[types == "match"] >= thr, np.isin(types, NEGATIVES)
    out = {"threshold": thr, "balanced_acc": float(yes.mean() / 2 + (scores[neg] < thr).mean() / 2),
           "match_says_yes": float(yes.mean())}
    for t in NEGATIVES:
        if (types == t).any():
            out[f"{t}_says_no"] = float((scores[types == t] < thr).mean())
    if (types == "synonym").any():
        out["synonym_says_yes"] = float((scores[types == "synonym"] >= thr).mean())
    for d in DATASETS:
        m, n = scores[(data == d) & (types == "match")], scores[(data == d) & neg]
        if len(m) and len(n):
            out[f"{d}_balanced_acc"] = float((m >= thr).mean() / 2 + (n < thr).mean() / 2)
    return out
