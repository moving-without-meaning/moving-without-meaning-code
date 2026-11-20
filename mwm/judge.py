"""Loading the judge and scoring clips against sentences.

The released judge is an ensemble of five models trained with different seeds. Each model scores every frame; a
clip's score for a sentence is the mean of its five best frames inside the word's span (1 s before the word to 0.5 s
after it), and the ensemble score is the mean of the five models' scores.

    from mwm.judge import Ensemble
    judge = Ensemble.from_dir("weights/")                     # judge-s1.pt ... judge-s5.pt
    s = judge.span_scores(X, sentences, times)                # X: N x 60 x 528, one word time per clip
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import Judge
from .text import tokenize

T5_NAME = "t5-base"
T5_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"     # the T5 weights the paper's judge was tuned from
FPS = 15
WORD_SPAN = (1.0, 0.5)                                          # seconds before the word start, after the word end
TOP_K = 5


def build_t5(tune_layers: int | str, device):
    """T5-base encoder; the top `tune_layers` blocks and the final norm are trainable ("all" for every block)."""
    from transformers import T5EncoderModel
    t5 = T5EncoderModel.from_pretrained(T5_NAME, revision=T5_REVISION).to(device)
    blocks = t5.encoder.block
    n = len(blocks) if tune_layers == "all" else int(tune_layers)
    for p in t5.parameters():
        p.requires_grad = False
    for b in blocks[len(blocks) - n:]:
        for p in b.parameters():
            p.requires_grad = True
    for p in t5.encoder.final_layer_norm.parameters():
        p.requires_grad = True
    return t5


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(T5_NAME, revision=T5_REVISION, use_fast=True)


def _dilations(v):
    return tuple(int(x) for x in (v.split(",") if isinstance(v, str) else v))


def t5_states(t5, input_ids, mask, device) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        h = t5(input_ids=input_ids, attention_mask=mask).last_hidden_state
    return h.float()


class JudgeModel:
    """One trained model: motion/text towers plus its tuned T5."""

    def __init__(self, path: str | Path, device="cuda"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        self.config, self.device = cfg, device
        self.t5 = build_t5(cfg.get("tune_text", "4"), device)
        if "t5" in payload:                                       # full T5 state (training checkpoints)
            self.t5.load_state_dict(payload["t5"])
        else:                                                     # released: only the tuned T5 layers
            missing = self.t5.load_state_dict(payload["t5_tuned"], strict=False)
            if missing.unexpected_keys:
                raise ValueError(f"unexpected T5 keys {missing.unexpected_keys[:5]}")
        self.t5.eval()
        self.model = Judge(528, int(self.t5.config.d_model), int(cfg["model/d_model"]),
                           _dilations(cfg["model/dilations"]), float(cfg.get("dropout", 0.1)))
        self.model.load_state_dict(payload["model"])
        self.model.to(device).float().eval()
        self.normalize_text = bool(cfg.get("text_norm", True))
        self.tokenizer = load_tokenizer()

    @torch.no_grad()
    def text_vectors(self, sentences: list[str], chunk: int = 512) -> torch.Tensor:
        """N x 512 unit vectors, one per sentence (the marked word in its sentence)."""
        ids, att, tgt = tokenize(self.tokenizer, list(sentences), 64, self.normalize_text)
        out = []
        for i in range(0, len(ids), chunk):
            a = [torch.from_numpy(z[i:i + chunk]).to(self.device) for z in (ids, att, tgt)]
            out.append(self.model.encode_text(t5_states(self.t5, a[0], a[1], self.device), a[1], a[2]))
        return torch.cat(out) if out else torch.zeros(0, self.model.text_norm.normalized_shape[0], device=self.device)

    @torch.no_grad()
    def motion_tokens(self, X: np.ndarray, chunk: int = 256) -> torch.Tensor:
        """N x 60 x 528 normalised features -> N x 60 x 512 unit vectors (stored in half precision)."""
        return torch.cat([self.model.encode_motion_tokens(torch.from_numpy(np.asarray(X[i:i + chunk], np.float32))
                                                          .to(self.device)).half() for i in range(0, len(X), chunk)])


def span_mask(time, span=WORD_SPAN, frames: int = 60) -> np.ndarray:
    """Frames scored for a word spoken at time = (start, end) seconds within the clip.

    If fewer than five frames fall inside (a word at the clip edge), the five frames nearest the word centre are used."""
    m = np.ones(frames, bool)
    if span is None or time is None:
        return m
    t = np.arange(frames) / FPS
    m = (t >= time[0] - span[0]) & (t <= time[1] + span[1])
    if m.sum() < TOP_K:
        m = np.zeros(frames, bool); m[np.argsort(np.abs(t - (time[0] + time[1]) / 2))[:TOP_K]] = True
    return m


class Ensemble:
    def __init__(self, paths, device="cuda"):
        self.models = [JudgeModel(p, device) for p in paths]
        self.device = device

    @classmethod
    def from_dir(cls, folder, device="cuda", pattern="judge-s*.pt"):
        paths = sorted(Path(folder).glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no {pattern} in {folder}")
        return cls(paths, device)

    @torch.no_grad()
    def frame_scores(self, X: np.ndarray, sentences: list[str]) -> np.ndarray:
        """Per-frame cosine, averaged over the models: N clips x S sentences x 60 frames."""
        out = 0.0
        for m in self.models:
            tv = m.text_vectors(sentences).float()
            tok = m.motion_tokens(X)
            out = out + torch.einsum("ktd,nd->knt", tok.float(), tv).cpu().numpy() / len(self.models)
        return out

    @torch.no_grad()
    def pooled(self, X: np.ndarray, sentences: list[str], times, span=WORD_SPAN, *, per_model=False) -> np.ndarray:
        """Top-5 frame mean inside each clip's word span, for every (clip, sentence): N x S.

        `times` gives one word time per clip (the span is placed by the clip's own word). With per_model=True the
        result is M x N x S (one table per model) instead of the ensemble mean."""
        msk = torch.from_numpy(np.stack([span_mask(t, span) for t in times]))[:, None, :].to(self.device)
        res = []
        for m in self.models:
            tv = m.text_vectors(sentences).float()
            tok = m.motion_tokens(X)
            cur = torch.einsum("ktd,nd->knt", tok.float(), tv)
            res.append(cur.masked_fill(~msk, float("-inf")).topk(TOP_K, -1).values.mean(-1).cpu().numpy())
        res = np.stack(res)
        return res if per_model else sum(r / len(self.models) for r in res)

    @torch.no_grad()
    def pooled_jobs(self, X: np.ndarray, sentences: list[str], jobs, span=WORD_SPAN, *, per_model=False):
        """Many small scoring jobs over one shared set of clips and sentences.

        jobs: list of (clip rows into X, sentence columns into `sentences`, one word time per clip row). Every clip and
        sentence is encoded once per model. Returns one array per job: rows x columns (or models x rows x columns)."""
        out = [[] for _ in jobs]
        for m in self.models:
            tv = m.text_vectors(sentences).float()
            tok = m.motion_tokens(X)
            for j, (rows, cols, times) in enumerate(jobs):
                cur = torch.einsum("ktd,nd->knt", tok[torch.as_tensor(rows, device=tok.device)].float(),
                                   tv[torch.as_tensor(cols, device=tv.device)])
                msk = torch.from_numpy(np.stack([span_mask(t, span) for t in times]))[:, None, :].to(cur.device)
                out[j].append(cur.masked_fill(~msk, float("-inf")).topk(TOP_K, -1).values.mean(-1).cpu().numpy())
            del tok
        return [np.stack(o) if per_model else sum(r / len(self.models) for r in o) for o in out]


def adjusted(pooled: np.ndarray) -> np.ndarray:
    """Column 0 is the clip's own sentence, columns 1.. its unrelated sentences: own score minus their mean."""
    return pooled[..., 0] - pooled[..., 1:].mean(-1)
