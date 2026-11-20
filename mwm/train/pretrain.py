"""Masked-motion pretraining of the judge's motion encoder.

    python -m mwm.train.pretrain --out runs/pretrain

No text and no labels: about 30% of each clip's frames (three random 6-frame spans, topped up with single frames to 18
of 60) are replaced by a learned mask token, and the encoder plus a linear decoder rebuild all 528 channels of those
frames (smooth L1). Training clips: every fit clip of Seamless and GRW (GRW no-gesture clips included); the dev clips
give the reconstruction loss used to keep the best epoch. AdamW lr 3e-4, weight decay 0.01, cosine over 30 epochs,
batch 256, bf16 autocast, gradient norm clipped at 1.0. Writes ``<out>/best.pt``, the ``--init`` of train_judge.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from ..model import MaskedMotionReconstructor, MotionEncoder, contiguous_mask
from .data import load_clips, stack


def masked_loss(model, motion, fraction, span, generator):
    mask = contiguous_mask(len(motion), motion.shape[1], fraction, span, generator=generator, device=motion.device)
    return nn.functional.smooth_l1_loss(model(motion, mask)[mask], motion[mask])


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/pretrain"))
    ap.add_argument("--clips", type=Path, default=Path("data/clips"), help="prepared clips (see mwm/train/data.py)")
    ap.add_argument("--datasets", default="seamless,grw")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--mask-fraction", type=float, default=0.3)
    ap.add_argument("--mask-span", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--dilations", default="1,2,4,8,16,32")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20260927)
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    datasets = a.datasets.split(",")
    torch.manual_seed(a.seed)
    clips, arrays = load_clips(a.clips, [d for d in ("seamless", "grw", "beat2") if d in datasets])
    fit = torch.from_numpy(stack(arrays, [c for c in clips if c.role == "fit"]))
    dev = torch.from_numpy(stack(arrays, [c for c in clips if c.role == "dev"]))
    print(f"datasets {datasets}: fit clips {len(fit)}, dev clips {len(dev)}", flush=True)
    encoder = MotionEncoder(528, a.d_model, tuple(int(x) for x in a.dilations.split(",")), a.dropout)
    model = MaskedMotionReconstructor(encoder).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    cuda = str(a.device).startswith("cuda")
    a.out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(fit))
        gen = torch.Generator(device=a.device).manual_seed(a.seed + epoch)
        losses = []
        for i in tqdm(range(0, len(perm), a.batch), desc=f"pretrain epoch {epoch}/{a.epochs}", unit="batch",
                      dynamic_ncols=True):
            motion = fit[perm[i:i + a.batch]].to(a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                loss = masked_loss(model, motion, a.mask_fraction, a.mask_span, gen)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss))
        sched.step()
        model.eval()
        gen_dev = torch.Generator(device=a.device).manual_seed(a.seed + 10_000)    # the same dev masks every epoch
        with torch.no_grad():
            dev_loss = float(np.mean([float(masked_loss(model, dev[i:i + a.batch].to(a.device), a.mask_fraction,
                                                        a.mask_span, gen_dev)) for i in range(0, len(dev), a.batch)]))
        tqdm.write(f"epoch {epoch}: fit {np.mean(losses):.4f} dev {dev_loss:.4f}")
        if dev_loss < best:
            best = dev_loss
            torch.save({"motion_encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                        "config": {"motion_dim": 528, "d_model": a.d_model, "dilations": a.dilations,
                                   "datasets": datasets, "seed": a.seed},
                        "record": {"epoch": epoch, "fit_loss": float(np.mean(losses)), "dev_loss": dev_loss}},
                       a.out / "best.pt")
    print(f"best dev loss {best:.4f} -> {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
