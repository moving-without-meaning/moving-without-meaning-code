"""The ported training code against the code the paper's judges were trained with.

Both are run from the same seed on the same prepared data: the reference trainer for real (its main loop is observed
with a trace hook, nothing in it is changed) and the port through ``mwm.train.train_judge.Trainer``. The test checks
that they draw the same batches, compute the same loss terms, the same gradients and the same parameters after each
optimiser step, and the same dev selection score. Two steps are run: one in epoch 1 (T5 without dropout) and one in
epoch 2 (T5 in train mode), with the dev selection in between. Masked-motion pretraining is checked the same way on
its first step.

It needs the original scripts, so it is meant for the authors:

    MWM_REF_TRAIN=<original judge trainer .py> MWM_REF_PRETRAIN=<original pretraining .py> \\
    MWM_INIT=<pretrained encoder .pt> MWM_CLIPS=data/clips MWM_SWAPS=data/clips/dev_swaps.jsonl \\
    python tests/test_train_equivalence.py          # or: pytest -s tests/test_train_equivalence.py
"""
from __future__ import annotations

import builtins
import gc
import importlib.util
import inspect
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAPER_FLAGS = ("--mode baseline --batch 192 --neg-batch 48 --lr 0.0002 --encoder-lr-scale 0.5 --weight-decay 0.02 "
               "--dropout 0.1 --warmup 300 --logit-temperature 0.05 --pool-temperature 0.07 --train-pool smooth "
               "--w-t2m 0.5 --w-syn 2.0 --w-tie 2.0 --domain-weights 1,1,1 --patience 8 --ema 0.0 --within-domain "
               "--tune-text 4 --text-lr 2e-05 --text-model t5-base --mask-prob 0.15 --feat-noise 0.05 --objective both "
               "--w-abs 1.0 --w-contrast 1.0 --w-abs-swap 1.0 --w-abs-nogesture 1.0 --abs-per-domain --select pooled "
               "--select-domains seamless,grw --grw-fraction 1.0 --mirror-p 0.5 --holdout-words 0.0 --desc-mode none "
               "--text-norm --w-cross 1.0 --cross-k 7").split()
SEED, EPOCHS, STEPS = 20260927, 2, 1
TOL = 1e-6


class _Stop(Exception):
    pass


def _env(name):
    v = os.environ.get(name)
    if not v:
        msg = f"set {name} to run the equivalence test (see the module docstring)"
        try:
            import pytest
            pytest.skip(msg)
        except ImportError:
            raise SystemExit(msg)
    return v


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lines(fn, *texts):
    """Line numbers (in fn's file) of the first line of fn whose stripped text equals each of texts."""
    src, start = inspect.getsourcelines(fn)
    stripped = [s.strip() for s in src]
    return [start + stripped.index(t) for t in texts]


def _trace(fn, hooks, argv):
    """Run fn() with sys.argv = argv; hooks[line](frame_locals) is called before that line of fn runs."""
    code = fn.__code__

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno in hooks:
            hooks[frame.f_lineno](frame.f_locals)
        return local

    old = sys.argv
    sys.argv = argv
    sys.settrace(lambda frame, event, arg: local if frame.f_code is code else None)
    try:
        fn()
    except _Stop:
        pass
    finally:
        sys.settrace(None)
        sys.argv = old
        gc.collect(); torch.cuda.empty_cache()


def _cpu(named):
    return {n: p.detach().float().cpu().clone() for n, p in named}


def _grads(named):
    return {n: (p.grad.detach().float().cpu().clone() if p.grad is not None else None) for n, p in named}


def _maxdiff(a: dict, b: dict) -> float:
    assert a.keys() == b.keys(), (sorted(set(a) ^ set(b)))[:5]
    d = 0.0
    for k in a:
        if a[k] is None or b[k] is None:
            assert a[k] is None and b[k] is None, k
            continue
        d = max(d, float((a[k] - b[k]).abs().max()))
    return d


def _deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------- judge training
def reference_judge(path, init, tmp):
    mod = _load(path, "reference_trainer")
    real_open = builtins.open
    logs = str(Path(mod.ROOT) / "logs")
    mod.open = lambda p, *a, **k: real_open(Path(tmp) / Path(p).name if str(p).startswith(logs) else p, *a, **k)
    l_zero, l_step, l_after, l_dev = _lines(mod.main, "opt.zero_grad(set_to_none=True)",
                                            "opt.step(); sched.step(); step += 1", "if ema_model is not None:",
                                            "tr_a = single_pair_metrics([(eval_model, eval_t5)], [bank], arrays, probe_pairs, device)")
    steps, dev = [], []

    def tuned(f):
        return [("t5." + n, p) for n, p in f["t5"].named_parameters() if p.requires_grad]

    def at_zero(f):
        steps.append({"loss": f["loss"].item(), "m2t": f["l_m2t"].item(), "t2m": f["l_t2m"].item(),
                      "abs": f["l_abs"].item(), "cross": f["l_x"].item(), "batch": [c["id"] for c in f["batch"]],
                      "neg": [c["id"] for c in f["nb"]], "cross_cand": [list(c) for c in f["cand"]],
                      "t5_training": f["t5"].training, "model_training": f["model"].training})

    def at_step(f):
        steps[-1]["grads"] = _grads(list(f["model"].named_parameters()) + tuned(f) + [("head", f["abs_head"])])

    def at_after(f):
        steps[-1]["params"] = _cpu(list(f["model"].named_parameters()) + tuned(f) + [("head", f["abs_head"])])
        if len(steps) == EPOCHS * STEPS:
            raise _Stop

    def at_dev(f):
        dev.append(dict(f["dev_a"]))

    argv = ["train", "--run", "equivalence", "--seed", str(SEED), "--epochs", str(EPOCHS), "--steps-per-epoch",
            str(STEPS), "--init", init, "--ckpt-dir", tmp, "--device", "cuda:0"] + PAPER_FLAGS
    _trace(mod.main, {l_zero: at_zero, l_step: at_step, l_after: at_after, l_dev: at_dev}, argv)
    ref_mirror = mod.apply_aug.__globals__["mirror_channel_map"]()
    return steps, dev, ref_mirror


def ported_judge(clips, swaps, init, tmp):
    from mwm.train.train_judge import Trainer, parser
    a = parser().parse_args(["--out", tmp, "--seed", str(SEED), "--epochs", str(EPOCHS), "--steps-per-epoch",
                             str(STEPS), "--clips", clips, "--swaps", swaps, "--init", init, "--device", "cuda:0"])
    tr = Trainer(a)
    named = lambda: (list(tr.model.named_parameters()) + [("t5." + n, p) for n, p in tr.t5.named_parameters()
                                                         if p.requires_grad] + [("head", tr.head)])
    steps, dev = [], []
    for epoch in range(EPOCHS):
        for _ in range(STEPS):
            t5_training, model_training = tr.t5.training, tr.model.training
            t = tr.loss_terms()
            rec = {k: t[k].item() for k in ("loss", "m2t", "t2m", "abs", "cross")}
            rec.update(batch=[c.id for c in t["batch"]], neg=[c.id for c in t["neg"]], cross_cand=t["cross_cand"],
                       t5_training=t5_training, model_training=model_training)
            tr.backward(t["loss"])
            rec["grads"] = _grads(named())
            tr.optimizer_step()
            rec["params"] = _cpu(named())
            steps.append(rec)
        dev.append(tr.select())
    del tr
    gc.collect(); torch.cuda.empty_cache()
    return steps, dev


def test_judge_training_matches_reference():
    ref_path, init = _env("MWM_REF_TRAIN"), _env("MWM_INIT")
    clips, swaps = _env("MWM_CLIPS"), _env("MWM_SWAPS")
    _deterministic()
    with tempfile.TemporaryDirectory() as tmp:
        ref, ref_dev, ref_mirror = reference_judge(ref_path, init, tmp)
        new, new_dev = ported_judge(clips, swaps, init, tmp)
    from mwm.train.augment import mirror_channels
    perm, sign = mirror_channels()
    assert np.array_equal(perm, ref_mirror[0]) and np.array_equal(sign, ref_mirror[1]), "mirror map differs"
    assert len(ref) == len(new) == EPOCHS * STEPS
    print(f"\n{'step':>4} {'term':>6} {'reference':>14} {'port':>14} {'|diff|':>9}")
    for i, (r, n) in enumerate(zip(ref, new), 1):
        assert r["batch"] == n["batch"], f"step {i}: batches differ"
        assert r["neg"] == n["neg"], f"step {i}: no-gesture batches differ"
        assert r["cross_cand"] == n["cross_cand"], f"step {i}: cross-dataset candidates differ"
        assert (r["t5_training"], r["model_training"]) == (n["t5_training"], n["model_training"]), "train/eval modes"
        for k in ("loss", "m2t", "t2m", "abs", "cross"):
            d = abs(r[k] - n[k])
            print(f"{i:>4} {k:>6} {r[k]:14.8f} {n[k]:14.8f} {d:9.2e}")
            assert d <= TOL * max(1.0, abs(r[k])), f"step {i} {k}: {r[k]} vs {n[k]}"
        dg, dp = _maxdiff(r["grads"], n["grads"]), _maxdiff(r["params"], n["params"])
        print(f"{i:>4} max |grad diff| {dg:.2e}   max |param diff| after step {dp:.2e}   "
              f"(T5 train mode: {n['t5_training']})")
        assert dg <= TOL and dp <= TOL, f"step {i}: grads {dg} params {dp}"
    for e, (r, n) in enumerate(zip(ref_dev, new_dev), 1):
        print(f"epoch {e}: dev balanced acc reference {r['balanced_acc']:.6f} port {n['balanced_acc']:.6f}; "
              f"threshold {r['threshold']:.6f} / {n['threshold']:.6f}")
        for k in ("balanced_acc", "threshold", "match_says_yes", "other_says_no", "swap_says_no", "no_gesture_says_no",
                  "seamless_balanced_acc", "grw_balanced_acc"):
            assert abs(r[k] - n[k]) <= TOL, f"dev {k}: {r[k]} vs {n[k]}"


# ----------------------------------------------------------------------------- pretraining
def _pretrain_capture(fn, argv):
    l_append, = _lines(fn, "losses.append(float(loss))")
    out = {}

    def at_append(f):
        out["loss"] = f["loss"].item()
        out["perm"] = f["perm"][:512].clone()
        out["params"] = _cpu(f["model"].named_parameters())
        raise _Stop

    _trace(fn, {l_append: at_append}, argv)
    return out


def test_pretraining_matches_reference():
    ref_path, clips = _env("MWM_REF_PRETRAIN"), _env("MWM_CLIPS")
    _deterministic()
    with tempfile.TemporaryDirectory() as tmp:
        ref = _pretrain_capture(_load(ref_path, "reference_pretrain").main,
                                ["pretrain", "--device", "cuda:0", "--domains", "seamless,grw", "--out",
                                 str(Path(tmp) / "ref.pt")])
        from mwm.train import pretrain
        new = _pretrain_capture(pretrain.main, ["pretrain", "--device", "cuda:0", "--clips", clips, "--out", tmp])
    assert torch.equal(ref["perm"], new["perm"]), "first-epoch clip order differs"
    dp = _maxdiff(ref["params"], new["params"])
    print(f"\npretraining step 1: loss reference {ref['loss']:.8f} port {new['loss']:.8f}; "
          f"max |param diff| {dp:.2e}")
    assert abs(ref["loss"] - new["loss"]) <= TOL and dp <= TOL


if __name__ == "__main__":
    test_pretraining_matches_reference()
    test_judge_training_matches_reference()
    print("\nall equivalence checks passed")
