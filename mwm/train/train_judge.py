"""Train one judge model (the paper trains five, seeds 20260927, 20260928, 20260929, 202609210, 202609211).

    python -m mwm.train.train_judge --seed 20260927 --out runs/judge-s1

The defaults are the paper's recipe. Each step draws 192 gestured clips from the three datasets (counts from a
multinomial draw, equal weights) and 48 GRW clips in which the word is not gestured, augments them (mirror, noise,
frame masking) and minimises contrastive + yes/no + cross-dataset losses (mwm.train.losses). The motion encoder
starts from the masked-motion pretraining (``python -m mwm.train.pretrain``); T5-base is tuned in its top 4 blocks.

AdamW (weight decay 0.02, none on T5): motion encoder lr 1e-4, text heads and yes/no head 2e-4, T5 2e-5; 300 warm-up
steps then a cosine over 40 x 150 steps; gradient norm clipped at 1.0 (motion/text towers and T5, not the yes/no head).
T5 runs in eval mode (no dropout) during the first epoch and in train mode afterwards, as in the paper's runs.
After every epoch the dev balanced accuracy (mwm.train.select) is computed; the best epoch is kept and training stops
after 8 epochs without improvement. Output: ``<out>/best.pt`` (loadable by mwm.judge.JudgeModel), ``<out>/epochs.jsonl``
and ``<out>/summary.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..judge import build_t5, load_tokenizer, t5_states
from ..model import Judge
from ..text import tokenize
from . import losses as L
from .augment import Mirror, encode_train
from .data import DATASETS, Sampler, attach_swaps, load_clips, stack
from .select import dev_pairs, metrics, score_pairs

PKG = Path(__file__).resolve().parents[2]
SEEDS = (20260927, 20260928, 20260929, 202609210, 202609211)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    ap.add_argument("--clips", type=Path, default=Path("data/clips"), help="prepared clips (see mwm/train/data.py)")
    ap.add_argument("--swaps", type=Path, default=Path("data/clips/dev_swaps.jsonl"),
                    help="LLM word swaps of the dev clips, used as extra negatives in checkpoint selection (optional)")
    ap.add_argument("--init", type=Path, default=Path("runs/pretrain/best.pt"), help="pretrained motion encoder")
    ap.add_argument("--normalization", type=Path, default=PKG / "data/normalization.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=150)
    ap.add_argument("--batch", type=int, default=192, help="gestured clips per step")
    ap.add_argument("--neg-batch", type=int, default=48, help="GRW no-gesture clips per step")
    ap.add_argument("--lr", type=float, default=2e-4, help="text heads and yes/no head")
    ap.add_argument("--encoder-lr-scale", type=float, default=0.5, help="motion encoder lr = lr x this")
    ap.add_argument("--text-lr", type=float, default=2e-5, help="tuned T5 blocks")
    ap.add_argument("--tune-text", default="4", help="number of top T5 blocks tuned")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--logit-temperature", type=float, default=0.05)
    ap.add_argument("--pool-temperature", type=float, default=0.07)
    ap.add_argument("--w-t2m", type=float, default=0.5)
    ap.add_argument("--w-cross", type=float, default=1.0)
    ap.add_argument("--cross-k", type=int, default=7)
    ap.add_argument("--mask-prob", type=float, default=0.15)
    ap.add_argument("--feat-noise", type=float, default=0.05)
    ap.add_argument("--mirror-p", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--select-datasets", default="seamless,grw", help="dev clips used for checkpoint selection")
    return ap


class TextTable:
    """Token ids, attention masks and marked-word masks of every sentence, computed once."""

    def __init__(self, texts, max_length: int = 64):
        self.texts = sorted(set(texts))
        self.row = {t: i for i, t in enumerate(self.texts)}
        self.ids, self.att, self.tgt = tokenize(load_tokenizer(), self.texts, max_length, normalize=True)

    def get(self, texts, device):
        k = np.array([self.row[t] for t in texts])
        return tuple(torch.from_numpy(a[k]).to(device) for a in (self.ids, self.att, self.tgt))


class Trainer:
    """Model, T5, optimiser and data for one run; ``loss_terms`` builds one step's losses."""

    def __init__(self, a: argparse.Namespace):
        self.a, self.device = a, a.device
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        self.clips, self.arrays = load_clips(a.clips)
        self.n_swaps = attach_swaps(self.clips, a.swaps)
        used = [c for c in self.clips if c.role in ("fit", "dev")]
        self.text = TextTable([t for c in used for t in (c.text, c.swap, c.synonym) if t])
        self.t5 = build_t5(a.tune_text, self.device)            # loaded in eval mode; switched to train after epoch 1
        init = torch.load(a.init, map_location="cpu", weights_only=False)
        self.init_config = cfg = init["config"]
        dil = tuple(int(x) for x in str(cfg["dilations"]).split(","))
        self.model = Judge(int(cfg["motion_dim"]), int(self.t5.config.d_model), int(cfg["d_model"]), dil, a.dropout)
        self.model.motion_encoder.load_state_dict(init["motion_encoder"], strict=True)
        self.model.to(self.device)
        self.head = torch.nn.Parameter(torch.tensor([math.log(10.0), -3.0], device=self.device))
        self.t5_params = [p for p in self.t5.parameters() if p.requires_grad]
        enc = list(self.model.motion_encoder.parameters())
        rest = [p for n, p in self.model.named_parameters() if not n.startswith("motion_encoder.")]
        self.opt = torch.optim.AdamW([{"params": enc, "lr": a.lr * a.encoder_lr_scale},
                                      {"params": rest + [self.head], "lr": a.lr},
                                      {"params": self.t5_params, "lr": a.text_lr, "weight_decay": 0.0}],
                                     weight_decay=a.weight_decay)
        total = a.epochs * a.steps_per_epoch
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        self.mirror = Mirror(a.normalization, self.device)
        self.rng = np.random.default_rng(a.seed)
        self.sampler = Sampler(self.clips, self.rng)
        self.sampler.skip_probe()
        self.dev = dev_pairs(self.clips, np.random.default_rng(11), a.select_datasets.split(","))

    def embed(self, texts, chunk: int = 512) -> torch.Tensor:
        """Unit sentence vectors; gradients reach the tuned T5 blocks."""
        out = []
        for i in range(0, len(texts), chunk):
            ids, att, tgt = self.text.get(texts[i:i + chunk], self.device)
            out.append(self.model.encode_text(t5_states(self.t5, ids, att, self.device), att, tgt))
        return torch.cat(out)

    def _augmented(self, clips):
        motion = torch.from_numpy(stack(self.arrays, clips)).to(self.device)
        return self.mirror.some(motion, [c.target for c in clips], self.rng, self.a.mirror_p)

    def loss_terms(self) -> dict:
        a, head = self.a, self.head
        T = a.pool_temperature
        batch = self.sampler.batch(a.batch)
        tokens = encode_train(self.model, self._augmented(batch), a.mask_prob, a.feat_noise)
        s = L.smooth_max_scores(tokens, self.embed([c.text for c in batch]), T)
        data = [c.dataset for c in batch]
        masked = torch.from_numpy(L.excluded_pairs([c.target for c in batch], data)).to(self.device)
        m2t, t2m = L.contrastive(s, masked, a.logit_temperature)
        l_abs = L.yes_no_per_dataset(s, masked, data, head, DATASETS)
        neg = self.sampler.no_gesture(a.neg_batch)
        nm = self._augmented(neg)
        ne = self.embed([c.text for c in neg])
        ns = L.smooth_max_scores(encode_train(self.model, nm, a.mask_prob, a.feat_noise), ne, T)
        k = torch.arange(len(neg), device=self.device)
        l_abs = l_abs + L.no_gesture(ns[k, k], head)
        l_x, cand = torch.zeros((), device=self.device), []
        if a.w_cross > 0:
            rows, cand = self.sampler.cross(batch, a.cross_k)
            if rows:
                ex = self.embed([t for cs in cand for t in cs])
                l_x = L.cross_dataset(L.smooth_max_scores(tokens[rows], ex, T), a.cross_k, a.logit_temperature, head)
        loss = (m2t + a.w_t2m * t2m) + l_abs + a.w_cross * l_x
        return {"loss": loss, "m2t": m2t, "t2m": t2m, "abs": l_abs, "cross": l_x, "batch": batch, "neg": neg,
                "cross_cand": cand}

    def backward(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + self.t5_params, 1.0)

    def optimizer_step(self) -> None:
        self.opt.step(); self.sched.step()

    def select(self) -> dict:
        """Dev metrics in eval mode; both towers and T5 are left in train mode afterwards."""
        self.model.eval(); self.t5.eval()
        with torch.no_grad():
            m = metrics(score_pairs(self.model, self.embed, self.arrays, self.dev, self.device), self.dev)
        self.model.train(); self.t5.train()
        return m

    def config(self) -> dict:
        a = self.a
        return {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                "text_norm": True, "text_model": "t5-base", "model/d_model": int(self.init_config["d_model"]),
                "model/dilations": str(self.init_config["dilations"]), "n_dev_swaps": self.n_swaps,
                "fit_counts": {d: len(v) for d, v in self.sampler.positives.items()}}

    def save(self, path: Path, record: dict) -> None:
        tuned = {n for n, p in self.t5.named_parameters() if p.requires_grad}
        torch.save({"config": self.config(),
                    "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    "t5_tuned": {k: v.detach().cpu() for k, v in self.t5.state_dict().items() if k in tuned},
                    "abs_head": self.head.detach().cpu(), "record": record}, path)


def train(a: argparse.Namespace) -> dict:
    a.out.mkdir(parents=True, exist_ok=True)
    tr = Trainer(a)
    print({f"fit_{d}": len(v) for d, v in tr.sampler.positives.items()}, "no-gesture:", len(tr.sampler.no_gesture_pool),
          "dev pairs:", len(tr.dev), "dev swaps:", tr.n_swaps, flush=True)
    best, best_epoch, bad = -1.0, -1, 0
    log_path = a.out / "epochs.jsonl"
    log_path.write_text("")
    for epoch in range(1, a.epochs + 1):
        sums = dict.fromkeys(("loss", "m2t", "t2m", "abs", "cross"), 0.0)
        bar = tqdm(range(a.steps_per_epoch), desc=f"epoch {epoch}/{a.epochs}", unit="step", dynamic_ncols=True)
        for _ in bar:
            terms = tr.loss_terms()
            tr.backward(terms["loss"])
            tr.optimizer_step()
            for k in sums:
                sums[k] += float(terms[k])
            bar.set_postfix(loss=f"{sums['loss'] / (bar.n + 1):.3f}")
        dev = tr.select()
        log = {"epoch": epoch, **{f"train/{k}": v / a.steps_per_epoch for k, v in sums.items()},
               **{f"dev/{k}": v for k, v in dev.items()}, "lr": tr.sched.get_last_lr()[-1],
               "yes_no/scale": float(tr.head[0].exp()), "yes_no/bias": float(tr.head[1])}
        with open(log_path, "a") as f:
            f.write(json.dumps(log) + "\n")
        tqdm.write(f"epoch {epoch}: loss {log['train/loss']:.3f} | dev balanced acc {dev['balanced_acc']:.3f} "
                   + " ".join(f"{d} {dev[f'{d}_balanced_acc']:.3f}" for d in DATASETS if f"{d}_balanced_acc" in dev))
        if dev["balanced_acc"] > best:
            best, best_epoch, bad = dev["balanced_acc"], epoch, 0
            tr.save(a.out / "best.pt", {"epoch": epoch, "dev": dev})
        else:
            bad += 1
            if bad >= a.patience:
                tqdm.write(f"early stop: no dev gain for {a.patience} epochs (best {best:.3f} at epoch {best_epoch})")
                break
    summary = {"seed": a.seed, "best_dev_balanced_acc": best, "best_epoch": best_epoch}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> None:
    train(parser().parse_args(argv))


if __name__ == "__main__":
    main()
