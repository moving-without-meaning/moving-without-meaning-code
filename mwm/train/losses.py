"""The judge's training losses.

All terms work on S, the B x N matrix of pooled scores between B clips and N sentences (clip i's own sentence is
column i). Pooling during training is a smooth maximum over the 60 frames.

* Contrastive: each clip must pick its own sentence among the batch's sentences (m2t), and each sentence its own clip
  (t2m, weight 0.5). Sentences of other clips with the same marked word are left out (they may well match), and so
  are sentences from other datasets (they differ in style, which would be an easy cue).
* Yes/no: a sigmoid on a * S + b (one scale and bias shared by all datasets) says "matches" for the own sentence and
  "does not" for the other valid sentences; the two means are taken per dataset, then averaged over datasets, so no
  dataset sits above or below the shared threshold as a whole. GRW clips in which the word is not gestured add a "no"
  for their own sentence.
* Cross-dataset: a clip against 1 sentence of the same word and k = 7 of other words, all from ONE other dataset,
  so only meaning (not the dataset's sentence style) separates them; softmax plus the same yes/no terms.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F


def smooth_max_scores(tokens: torch.Tensor, text: torch.Tensor, temperature: float) -> torch.Tensor:
    """(B, T, d) frame vectors x (N, d) sentence vectors -> (B, N) smooth maximum of the per-frame cosines."""
    curves = torch.einsum("btd,nd->bnt", tokens, text)
    return temperature * (torch.logsumexp(curves / temperature, dim=-1) - math.log(curves.shape[-1]))


def excluded_pairs(targets: list[str], datasets: list[str]) -> np.ndarray:
    """B x B: True where clip i is not contrasted with sentence j (same marked word or another dataset)."""
    t, d = np.array(targets), np.array(datasets)
    other = np.arange(len(t))[:, None] != np.arange(len(t))[None, :]
    return ((t[:, None] == t[None, :]) & other) | (d[:, None] != d[None, :])


def contrastive(s: torch.Tensor, masked: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(m2t, t2m) softmax losses over the batch; own sentence on the diagonal."""
    eye = torch.eye(len(s), dtype=torch.bool, device=s.device)
    logits = (s / temperature).masked_fill(masked, float("-inf"))
    m2t = (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~eye, float("-inf")), 1)).mean()
    lt = (s.T / temperature).masked_fill(masked.T, float("-inf"))
    t2m = F.cross_entropy(lt, torch.arange(len(s), device=s.device))
    return m2t, t2m


def yes_no_logits(s: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """head = (log scale, bias), initialised at (log 10, -3)."""
    return head[0].exp() * s + head[1]


def yes_no_per_dataset(s: torch.Tensor, masked: torch.Tensor, datasets: list[str], head: torch.Tensor,
                       order) -> torch.Tensor:
    """Mean BCE of the own sentences plus mean BCE of the valid other sentences, per dataset, averaged."""
    eye = torch.eye(len(s), dtype=torch.bool, device=s.device)
    bce = F.binary_cross_entropy_with_logits(yes_no_logits(s, head), eye.float(), reduction="none")
    other = ~eye & ~masked
    d = np.array(datasets)
    parts = []
    for name in order:
        rows = torch.from_numpy(d == name).to(s.device)[:, None]
        if rows.any():
            parts.append(bce[eye & rows].mean() + bce[other & rows].mean())
    return torch.stack(parts).mean()


def no_gesture(own: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """"No" for clips in which the marked word is not gestured, scored on their own sentence."""
    return F.softplus(yes_no_logits(own, head)).mean()


def cross_dataset(sx: torch.Tensor, k: int, temperature: float, head: torch.Tensor) -> torch.Tensor:
    """sx: R x R(k+1) scores of R clips against all candidates; row r's own candidates are columns r(k+1)..,
    the same-word sentence first."""
    k1 = k + 1
    r = len(sx)
    gi = torch.arange(r, device=sx.device)[:, None] * k1 + torch.arange(k1, device=sx.device)[None, :]
    sx = sx.gather(1, gi)
    ce = F.cross_entropy(sx / temperature, torch.zeros(r, dtype=torch.long, device=sx.device))
    target = (torch.arange(k1, device=sx.device) == 0).float().expand_as(sx)
    bx = F.binary_cross_entropy_with_logits(yes_no_logits(sx, head), target, reduction="none")
    return ce + bx[:, 0].mean() + bx[:, 1:].mean()
