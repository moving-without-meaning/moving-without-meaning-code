"""GRW: download, crop, reconstruct and featurise the YouTube clips the paper used.

GRW (Hegde et al., https://github.com/Sindhu-Hegde/grw) annotates 4-s windows of YouTube videos with a target word,
its speech time and whether the speaker gestures about it. The paper's clip list, with roles, labels, text and word
times, is ``data/manifests/grw_clips.jsonl.gz`` (keyed by GRW annotation file and ``fname``). The clip set and the
text cannot be rebuilt from scratch exactly (videos disappear, the list grew over several acquisition rounds), so
every step here starts from that manifest. Steps, in order:

    python -m mwm.data.grw download --out grw/ [--set benchmark] [--cookies cookies.txt]
    python -m mwm.data.grw crop --out grw/ --annotations grw/files
    python -m mwm.data.grw reconstruct --out grw/ --multihmr third_party/multi-hmr --dinov2 dinov2 --gpu 0
    python -m mwm.data.grw hands --out grw/ --hamer third_party/hamer --gpu 0
    python -m mwm.data.grw features --out grw/

``download`` fetches a 16-s section per clip (10 s of context, the 4-s window, 1 s margins) with yt-dlp. ``crop``
cuts the person crop exactly as GRW's preprocessing (grey padding 110, bounding box on the padded frame, 25 fps),
keeping the 10 s before the window. ``reconstruct`` runs Multi-HMR (naver/multi-hmr @ 651fb41, multiHMR_672_L,
DINOv2 @ e1277af) on every frame and follows one person by position and body shape. ``hands`` runs HaMeR
(geopavlakos/hamer @ 3a01849, ViTPose from its repo) on the 4-s window +- 0.5 s. ``features`` replaces Multi-HMR's
fingers by HaMeR's where a hand was found, rejects clips with a tracking gap over 0.5 s or under 99 % valid frames,
fills gaps by SLERP, smooths (Savitzky-Golay on 6D rotations: window 5 on all joints, then 9 on the fingers) and
writes 60 x 528 judge features. ``transcribe`` / ``recover-text`` redo the paper's text recovery (optional).
"""
from __future__ import annotations

import argparse
import ast
import csv
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np

from .common import PKG, ffmpeg, manifest, read_jsonl, write_jsonl

FPS = 25                       # GRW crops are resampled to 25 fps
QUERY = 4.0                    # the annotated window
CONTEXT, MARGIN = 10.0, 1.0    # seconds of context before the window, cut margin of the download
PRE, SPEECH = 0.975, 6.0       # generator audio: 6 s starting 0.975 s before the crop
PAD_VALUE, RESIZE_FRAME_THRESHOLD, TARGET_HEIGHT = 110, 3000, 480
YT_FORMAT = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4"
BLOCKED = ("sign in to confirm", "not a bot", "the page needs to be reloaded")


def key(clip_id: str) -> str:
    return clip_id.replace("/", "__")


def select(args) -> list[dict]:
    rows = manifest("grw_clips")
    if args.set == "benchmark":
        ids = {r["clip"] for r in manifest("grw_benchmark_inputs")}
        rows = [r for r in rows if r["id"] in ids]
    elif args.set != "all":
        rows = [r for r in rows if r["set"] == args.set]
    if args.roles:
        rows = [r for r in rows if r["role"] in args.roles]
    return rows[args.shard::args.num_shards]


def section(r: dict) -> dict:
    """Times of the context download (YouTube seconds) and of the window inside it."""
    q0, q1 = r["source_video_start"], r["source_video_end"]
    start = max(0.0, q0 - CONTEXT)
    return {"query_start": q0, "query_end": q1, "context_start": start, "download_start": max(0.0, start - MARGIN),
            "download_end": q1 + MARGIN}


# ----------------------------------------------------------------------------------------------------------- download
def download(args):
    """yt-dlp sections, sequential with a pause (YouTube rate-limits); resumable, failures logged."""
    out = args.out / "clips"; out.mkdir(parents=True, exist_ok=True)
    log = (out / "download_log.jsonl").open("a")
    ytdlp = [args.yt_dlp] + (["--js-runtimes", args.js_runtime] if args.js_runtime else [])
    streak = 0
    for r in select(args):
        dst, side = out / f"{key(r['id'])}.mp4", out / f"{key(r['id'])}.json"
        if dst.is_file() and side.is_file():
            continue
        t = section(r)
        cmd = [*ytdlp, "--geo-bypass", "--no-warnings", "--ffmpeg-location", ffmpeg(),
               "--download-sections", f"*{t['download_start']:.2f}-{t['download_end']:.2f}", "--force-keyframes-at-cuts",
               "-f", YT_FORMAT, "--merge-output-format", "mp4", "-o", str(dst),
               f"https://www.youtube.com/watch?v={r['youtube_id']}"]
        if args.cookies:
            cmd += ["--cookies", str(args.cookies)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        ok = p.returncode == 0 and dst.is_file() and dst.stat().st_size > 0 and has_av(dst)
        if ok:
            side.write_text(json.dumps({"id": r["id"], **t}, indent=1))
        elif dst.exists():
            dst.unlink()
        err = None if ok else (p.stderr.strip().splitlines() or ["no output"])[-1]
        log.write(json.dumps({"id": r["id"], "status": "ok" if ok else "failed", "error": err}) + "\n"); log.flush()
        streak = 0 if ok or not any(b in (err or "").lower() for b in BLOCKED) else streak + 1
        if streak >= 5:
            raise SystemExit("YouTube is refusing requests (bot check). Wait, pass --cookies, or install a JS runtime "
                             "for yt-dlp (see https://github.com/yt-dlp/yt-dlp/wiki/EJS), then rerun to resume.")
        time.sleep(args.sleep)


def has_av(path) -> bool:
    p = subprocess.run([ffmpeg("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)
    return p.returncode == 0 and {"video", "audio"} <= set(p.stdout.split())


# ----------------------------------------------------------------------------------------------------------- crop
def annotations(folder: Path) -> dict:
    """GRW annotation rows by (annotation file, fname)."""
    out = {}
    for f in ("semantic_classification_train", "semantic_classification_test",
              "semantic_classification_test_unseen_words"):
        with open(folder / f"{f}.csv", newline="") as h:
            out.update({(f, r["fname"]): r for r in csv.DictReader(h)})
    return out


def crop_one(src: Path, dst: Path, ann: dict, t: dict) -> str:
    """Person crop from the context clip: 10 s of context + the window, 25 fps, original audio (AAC)."""
    import cv2
    trim = t["context_start"] - t["download_start"]
    dur = t["query_end"] - t["context_start"]
    expected = round(dur * FPS)
    x1, y1, x2, y2 = [int(v) for v in ast.literal_eval(ann["bbox"])]
    pad, w0, h0 = int(float(ann["pad"])), int(float(ann["source_width"])), int(float(ann["source_height"]))
    resize = int(float(ann["num_frames"])) > RESIZE_FRAME_THRESHOLD
    with tempfile.TemporaryDirectory() as tmp:
        resampled, cropped = Path(tmp) / "context.avi", Path(tmp) / "cropped.avi"
        subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                        "-ss", f"{trim:.3f}", "-t", f"{dur:.3f}", "-qscale:v", "2", "-async", "1", "-r", str(FPS),
                        str(resampled)], check=True)
        cap, writer, n = cv2.VideoCapture(str(resampled)), None, 0
        while n < expected:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != w0 or frame.shape[0] != h0:
                frame = cv2.resize(frame, (w0, h0), interpolation=cv2.INTER_LINEAR)
            if x2 <= x1 or y2 <= y1:
                continue
            frame = np.pad(frame, ((pad, pad), (pad, pad), (0, 0)), constant_values=PAD_VALUE)[y1:y2, x1:x2]
            if resize:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (int(round(w * TARGET_HEIGHT / h)), TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)
            if writer is None:
                writer = cv2.VideoWriter(str(cropped), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (frame.shape[1], frame.shape[0]))
            writer.write(frame.astype(np.uint8)); n += 1
        cap.release()
        if writer is None:
            raise RuntimeError("no valid cropped frames")
        writer.release()
        subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(cropped),
                        "-i", str(resampled), "-map", "0:v:0", "-map", "1:a:0?", "-vf", "scale=in_range=full:out_range=tv",
                        "-color_range", "tv", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                        "-c:a", "aac", "-b:a", "128k", "-shortest", str(dst)], check=True)
    return f"{n} frames"


def crop(args):
    ann = annotations(args.annotations)
    out = args.out / "crops"; out.mkdir(parents=True, exist_ok=True)
    for r in select(args):
        src, dst = args.out / "clips" / f"{key(r['id'])}.mp4", out / f"{key(r['id'])}.mp4"
        if not src.is_file() or (dst.is_file() and dst.with_suffix(".json").is_file()):
            continue
        t = json.loads(src.with_suffix(".json").read_text())
        try:
            detail = crop_one(src, dst, ann[(r["annotation"], r["fname"])], t)
        except (RuntimeError, subprocess.CalledProcessError) as e:
            print(f"crop failed {r['id']}: {e}"); continue
        q = t["query_start"] - t["context_start"]
        dst.with_suffix(".json").write_text(json.dumps({**t, "query_start_seconds_in_output": q, "detail": detail}, indent=1))


# ----------------------------------------------------------------------------------------------- generator audio
def clip_files(root: Path, clip_id: str) -> tuple[Path, Path, float]:
    """(context clip, crop, start of the window inside the crop) of a downloaded and cropped clip."""
    clip, crop_ = root / "clips" / f"{key(clip_id)}.mp4", root / "crops" / f"{key(clip_id)}.mp4"
    if not clip.is_file() or not crop_.is_file():
        raise FileNotFoundError(f"{clip_id}: run `mwm.data.grw download` and `crop` first")
    return clip, crop_, float(json.loads(crop_.with_suffix(".json").read_text())["query_start_seconds_in_output"])


def pcm(path, start=None, length=None, rate=8000) -> np.ndarray:
    """Mono z-scored PCM of a media file (for cross-correlation)."""
    cmd = [ffmpeg(), "-v", "error"] + (["-ss", f"{start:.3f}"] if start is not None else []) + ["-i", str(path)]
    cmd += (["-t", f"{length:.3f}"] if length is not None else []) + ["-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    v = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


def ncc_offset(a: np.ndarray, b: np.ndarray, rate=8000) -> tuple[float, float]:
    """Where template ``b`` sits in ``a`` (seconds) and the match strength: argmax of correlate(a, b, 'valid') / len(b)."""
    if len(a) < len(b):
        return float("nan"), float("nan")
    n = len(a) + len(b) - 1; nfft = 1 << (n - 1).bit_length()
    full = np.fft.irfft(np.fft.rfft(a, nfft) * np.fft.rfft(b[::-1], nfft), nfft)
    score = full[len(b) - 1:len(a)] / len(b)
    k = int(np.argmax(score))
    return k / rate, float(score[k])


def duration(path) -> float:
    out = subprocess.run([ffmpeg("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True).stdout.strip()
    return float(out)


def cut_generator_audio(clip: Path, crop_: Path, q0: float, dst: Path, min_strength: float = 0.5) -> dict:
    """6 s of 16-kHz PCM from the clip, starting 0.975 s before the crop's window (located by cross-correlation)."""
    off, strength = ncc_offset(pcm(clip), pcm(crop_, q0, QUERY))
    if not strength >= min_strength:
        raise RuntimeError(f"crop audio not found in {clip} (strength {strength:.2f})")
    start = max(0.0, off - PRE)
    length = min(SPEECH, duration(clip) - start)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(clip),
                    "-t", f"{length:.3f}", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)], check=True)
    return {"crop_offset": round(off, 4), "strength": round(strength, 4), "cut_start": round(start, 4)}


def _write_word_textgrid(words: list[dict], path: Path, xmax: float) -> None:
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {xmax:.6f}",
             "tiers? <exists>", "size = 1", "item []:", "    item [1]:", '        class = "IntervalTier"',
             '        name = "words"', "        xmin = 0", f"        xmax = {xmax:.6f}", f"        intervals: size = {len(words)}"]
    for i, w in enumerate(words, 1):
        lines += [f"        intervals [{i}]:", f"            xmin = {w['start']:.6f}", f"            xmax = {w['end']:.6f}",
                  f'            text = "{w["word"]}"']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_ASR = None


def align_words(wav: Path, dst: Path, mfa: str = "mfa") -> str:
    """Word/phone TextGrid of a generator WAV: whisper-tiny.en words, MFA english_us_arpa timings (MFA 3.4.2).

    Falls back to whisper's own word timestamps when MFA fails (2 of the 606 benchmark windows)."""
    global _ASR
    import librosa
    from transformers import pipeline
    if _ASR is None:
        _ASR = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", device=-1)
    audio, _ = librosa.load(str(wav), sr=16000)
    dur = len(audio) / 16000
    res = _ASR(audio, batch_size=8, return_timestamps="word")
    words = [{"word": c["text"].strip(), "start": float(c["timestamp"][0] or 0.0),
              "end": float(c["timestamp"][1] if c["timestamp"][1] is not None else dur)} for c in res.get("chunks", [])]
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus"; corpus.mkdir()
        shutil.copy2(wav, corpus / "tmp.wav"); (corpus / "tmp.lab").write_text(res["text"], encoding="utf-8")
        p = subprocess.run([mfa, "align", "--clean", "--single_speaker", "--quiet", str(corpus), "english_us_arpa",
                            "english_us_arpa", str(corpus)], capture_output=True, text=True, timeout=1800)
        if p.returncode == 0 and (corpus / "tmp.TextGrid").is_file():
            shutil.copy2(corpus / "tmp.TextGrid", dst)
            return "native"
    words = [w for w in words if w["word"]]
    _write_word_textgrid(words, dst, max([dur] + [w["end"] for w in words]))
    return "fallback"


# ------------------------------------------------------------------------------------------- Multi-HMR (body)
SHAPE_TOLERANCE, SHAPE_HISTORY, REANCHOR_AFTER_MISSES = 0.8, 30, 15


class PrimaryTracker:
    """Follows one person by position and body shape (distance of betas to the track's running median)."""

    def __init__(self):
        self.prev_loc, self.history, self.misses = None, deque(maxlen=SHAPE_HISTORY), 0

    def _anchor(self, persons):
        self.history.clear()
        return max(persons, key=lambda p: p["score"])

    def update(self, persons: list[dict]):
        if not persons:
            self.misses += 1
            return None
        ref = np.median(np.stack(self.history), axis=0) if self.history else None
        if ref is None or self.prev_loc is None:
            chosen = self._anchor(persons)
        else:
            cands = [p for p in persons if float(np.linalg.norm(p["shape"][:10] - ref)) <= SHAPE_TOLERANCE]
            if cands:
                chosen = cands[int(np.argmin([np.linalg.norm(p["loc"] - self.prev_loc) for p in cands]))]
                self.misses = 0
            elif self.misses >= REANCHOR_AFTER_MISSES:
                chosen = self._anchor(persons); self.misses = 0
            else:
                self.misses += 1
                return None
        self.prev_loc = chosen["loc"].copy()
        self.history.append(chosen["shape"][:10].copy())
        return chosen


def extract_frames(video: Path, out: Path, start: float = 0.0, length: float | None = None) -> dict:
    """JPEG frames at the video's native rate (``-vsync 0``), with a timestamp index."""
    meta = json.loads(subprocess.check_output([ffmpeg("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                                               "stream=width,height,avg_frame_rate,r_frame_rate", "-of", "json", str(video)]))
    s = meta["streams"][0]; num, _, den = (s.get("avg_frame_rate") or s["r_frame_rate"]).partition("/")
    fps = float(num) / float(den or 1)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}"]
    cmd += (["-t", f"{length:.3f}"] if length is not None else []) + ["-i", str(video), "-vsync", "0", "-q:v", "2",
                                                                       str(out / "frames/frame_%06d.jpg")]
    subprocess.check_call(cmd)
    files = sorted((out / "frames").glob("frame_*.jpg"))
    index = {"width": int(s["width"]), "height": int(s["height"]), "fps_native": fps, "start_sec": start,
             "frame_offset": int(round(start * fps)),
             "frames": [{"path": p.name, "t_sec": start + i / fps} for i, p in enumerate(files)]}
    (out / "frames_index.json").write_text(json.dumps(index))
    return index


class MultiHMR:
    """Thin wrapper around the official Multi-HMR repo (SMPL-X model files must be in ``smplx_dir/smplx``)."""

    def __init__(self, repo: Path, dinov2: Path, smplx_dir: Path, ckpt_dir: Path, device="cuda",
                 model_name="multiHMR_672_L"):
        import torch
        sys.path.insert(0, str(repo)); os.chdir(repo)
        _hub_load = torch.hub.load
        torch.hub.load = lambda r, *a, **k: (_hub_load(str(dinov2), *a, **{**k, "source": "local"})
                                             if "dinov2" in str(r) else _hub_load(r, *a, **k))
        import utils.constants as constants
        constants.SMPLX_DIR, constants.CACHE_DIR_MULTIHMR = str(smplx_dir), str(ckpt_dir)
        from model import Model
        ckpt = torch.load(Path(ckpt_dir) / f"{model_name}.pt", map_location=device, weights_only=False)
        kw = dict(vars(ckpt["args"])); kw["type"] = ckpt["args"].train_return_type; kw["img_size"] = ckpt["args"].img_size[0]
        self.model = Model(**kw).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.model.eval()
        self.device, self.name, self.torch = device, model_name, torch

    def __call__(self, frames_dir: Path, index: dict, det_thresh=0.3, fov=60.0) -> dict:
        from PIL import Image, ImageOps
        from utils import get_focalLength_from_fieldOfView, normalize_rgb
        torch, size = self.torch, int(self.model.img_size)
        K = torch.eye(3, device=self.device)
        K[0, 0] = K[1, 1] = get_focalLength_from_fieldOfView(fov=fov, img_size=size)
        K[0, -1] = K[1, -1] = size // 2
        K = K.unsqueeze(0)
        n = len(index["frames"]); tracker = PrimaryTracker()
        out = {k: np.zeros((n,) + s, np.float32) for k, s in
               {"rotvec": (53, 3), "shape": (10,), "transl": (3,), "transl_pelvis": (3,), "loc": (2,), "score": ()}.items()}
        valid = np.zeros(n, bool)
        for i, f in enumerate(index["frames"]):
            img = ImageOps.pad(ImageOps.contain(Image.open(frames_dir / f["path"]).convert("RGB"), (size, size)), size=(size, size))
            x = torch.from_numpy(normalize_rgb(np.asarray(img))).unsqueeze(0).to(self.device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=True):
                humans = self.model(x, is_training=False, nms_kernel_size=3, det_thresh=det_thresh, K=K)
            persons = [{"score": float(h["scores"].float().cpu()), "loc": h["loc"].float().cpu().numpy(),
                        "rotvec": h["rotvec"].float().cpu().numpy(), "shape": h["shape"].float().cpu().numpy(),
                        "transl": h["transl"].float().cpu().numpy(),
                        "transl_pelvis": h["transl_pelvis"].float().cpu().numpy().reshape(3)} for h in humans]
            p = tracker.update(persons)
            if p is not None:
                valid[i] = True
                for k in out:
                    out[k][i] = p[k][:10] if k == "shape" else p[k]
        return {**out, "valid": valid, "timestamps": np.array([f["t_sec"] for f in index["frames"]]),
                "fps_native": np.float64(index["fps_native"]), "width": np.int32(index["width"]),
                "height": np.int32(index["height"]), "model_name": np.asarray(self.name)}


def reconstruct(args):
    """Multi-HMR on the crop: all frames for clips the paper tracked with context, else only the 4-s window."""
    model = MultiHMR(args.multihmr, args.dinov2, args.smplx_dir, args.ckpt_dir, device=f"cuda:{args.gpu}")
    for r in select(args):
        crop_ = args.out / "crops" / f"{key(r['id'])}.mp4"; d = args.out / "recon" / key(r["id"])
        if not crop_.is_file() or (d / "multihmr_raw.npz").is_file():
            continue
        q0 = float(json.loads(crop_.with_suffix(".json").read_text())["query_start_seconds_in_output"])
        index = extract_frames(crop_, d, *((0.0, None) if r["context_clip"] else (q0, QUERY)))
        res = model(d / "frames", index)
        np.savez_compressed(d / "multihmr_raw.npz", **res, query_start=np.float64(q0 if r["context_clip"] else 0.0))
        shutil.rmtree(d / "frames")


# ---------------------------------------------------------------------------------------------- HaMeR (fingers)
KP_LEFT, KP_RIGHT, KP_CONF, KP_MIN = slice(-42, -21), slice(-21, None), 0.5, 4


@functools.lru_cache(maxsize=2)
def _smplx_body(path: str, device: str):
    import smplx
    return smplx.create(path, model_type="smplx", gender="neutral", use_face_contour=False, num_betas=10,
                        num_expression_coeffs=10, ext="npz", use_pca=False).to(device).eval()


def person_boxes(raw, smplx_model: Path, device, fov=60.0, img_size=672, margin=0.08) -> np.ndarray:
    """Project the Multi-HMR body joints back into the frame (undoing the letterbox) -> person boxes."""
    import torch
    body = _smplx_body(str(smplx_model), device)
    w, h = int(raw["width"]), int(raw["height"])
    scale = min(img_size / w, img_size / h)
    pad_x, pad_y = (img_size - round(w * scale)) / 2.0, (img_size - round(h * scale)) / 2.0
    focal = (img_size / 2.0) / np.tan(np.deg2rad(fov) / 2.0); c = img_size // 2
    boxes = np.full((len(raw["rotvec"]), 4), np.nan, np.float32)
    idx = np.flatnonzero(raw["valid"])
    with torch.no_grad():
        for s in range(0, len(idx), 256):
            sel = idx[s:s + 256]; rv = torch.as_tensor(raw["rotvec"][sel], dtype=torch.float32, device=device)
            z3 = torch.zeros(len(sel), 3, device=device)
            o = body(betas=torch.as_tensor(raw["shape"][sel], dtype=torch.float32, device=device), global_orient=rv[:, 0],
                     body_pose=rv[:, 1:22].reshape(len(sel), -1), left_hand_pose=rv[:, 22:37].reshape(len(sel), -1),
                     right_hand_pose=rv[:, 37:52].reshape(len(sel), -1), jaw_pose=rv[:, 52], leye_pose=z3, reye_pose=z3,
                     transl=z3, expression=torch.zeros(len(sel), 10, device=device), return_verts=False)
            J = (o.joints - o.joints[:, :1]).cpu().numpy() + raw["transl_pelvis"][sel][:, None]
            z = np.clip(J[..., 2], 1e-3, None)
            ox = (focal * J[..., 0] / z + c - pad_x) / scale; oy = (focal * J[..., 1] / z + c - pad_y) / scale
            x1, x2, y1, y2 = ox.min(1), ox.max(1), oy.min(1), oy.max(1)
            mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
            boxes[sel] = np.stack([np.clip(x1 - mw, 0, w - 1), np.clip(y1 - mh, 0, h - 1),
                                   np.clip(x2 + mw, 0, w - 1), np.clip(y2 + mh, 0, h - 1)], 1)
    return boxes


def hand_boxes(kps):
    """HaMeR demo rule: a hand box from the min/max of its keypoints if more than 3 have confidence > 0.5."""
    out = []
    for sl in (KP_LEFT, KP_RIGHT):
        k = kps[sl]; ok = k[:, 2] > KP_CONF
        out.append(np.array([k[ok, 0].min(), k[ok, 1].min(), k[ok, 0].max(), k[ok, 1].max()], np.float32)
                   if ok.sum() >= KP_MIN else None)
    return out


def hands(args):
    """HaMeR fingers for the frames of the 4-s window +- 0.5 s (hand crops rescaled by 2.5, batched)."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    rows = select(args); root = args.out.resolve(); smplx_model = Path(args.smplx_dir).resolve() / "smplx/SMPLX_NEUTRAL_2020.npz"
    sys.path.insert(0, str(args.hamer)); os.chdir(args.hamer)
    import cv2
    import torch
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.models import DEFAULT_CHECKPOINT, load_hamer
    from scipy.spatial.transform import Rotation
    from vitpose_model import ViTPoseModel
    device = "cuda"
    model, cfg = load_hamer(DEFAULT_CHECKPOINT); model = model.to(device).eval()
    pose = ViTPoseModel(device)
    for r in rows:
        d = root / "recon" / key(r["id"]); out = d / "hamer_raw.npz"
        if not (d / "multihmr_raw.npz").is_file() or out.is_file():
            continue
        raw = dict(np.load(d / "multihmr_raw.npz", allow_pickle=True)); index = json.loads((d / "frames_index.json").read_text())
        n = len(raw["valid"]); fps = 1.0 / float(np.median(np.diff(raw["timestamps"]))); q = float(raw["query_start"])
        lo, hi = max(0, int(np.floor((q - 0.5) * fps))), min(n, int(np.ceil((q + QUERY + 0.5) * fps)))
        boxes = person_boxes(raw, smplx_model, device)
        F = {s: np.full((n, 15, 3), np.nan, np.float32) for s in ("left", "right")}
        found = {s: np.zeros(n, bool) for s in ("left", "right")}
        pending = []
        cap = cv2.VideoCapture(str(root / "crops" / f"{key(r['id'])}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo + index["frame_offset"])
        for i in range(lo, hi):
            ok, img = cap.read()
            if not ok:
                break
            if not raw["valid"][i] or not np.isfinite(boxes[i]).all():
                continue
            vit = pose.predict_pose(img[:, :, ::-1], [np.concatenate([boxes[i], [1.0]])[None]])
            if not vit:
                continue
            hb = [(b, side) for b, side in zip(hand_boxes(vit[0]["keypoints"]), (0, 1)) if b is not None]
            if hb:
                ds = ViTDetDataset(cfg, img, np.stack([b for b, _ in hb]), np.array([s for _, s in hb], np.float32),
                                   rescale_factor=2.5)
                pending += [(i, s, ds[j]) for j, (_, s) in enumerate(hb)]
        cap.release()
        for s0 in range(0, len(pending), 64):
            chunk = pending[s0:s0 + 64]
            batch = torch.utils.data.default_collate([c[2] for c in chunk])
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            with torch.no_grad():
                hp = model(batch)["pred_mano_params"]["hand_pose"].cpu().numpy()
            for b, (i, right, _) in enumerate(chunk):
                side = "right" if right else "left"
                F[side][i] = Rotation.from_matrix(hp[b]).as_rotvec().astype(np.float32); found[side][i] = True
        np.savez_compressed(out, left_fingers=F["left"], right_fingers=F["right"], left_found=found["left"],
                            right_found=found["right"], window_frames=np.array([lo, hi]))


# --------------------------------------------------------------------------------------------------- features
FINGERS_LEFT, FINGERS_RIGHT = slice(22, 37), slice(37, 52)      # Multi-HMR's 53-joint layout


def multihmr_to_smplx(rotvec: np.ndarray) -> np.ndarray:
    """Multi-HMR's 53 joints (root, 21 body, 2 x 15 fingers, jaw) -> the 55 SMPL-X joints (eyes zero)."""
    pose = np.zeros((len(rotvec), 55, 3), np.float32)
    pose[:, :22] = rotvec[:, :22]; pose[:, 22] = rotvec[:, 52]
    pose[:, 25:40] = rotvec[:, 22:37]; pose[:, 40:55] = rotvec[:, 37:52]
    return pose


def _nearest_valid(values, valid):
    vi, ii = np.flatnonzero(valid), np.flatnonzero(~valid)
    pos = np.searchsorted(vi, ii)
    left, right = vi[np.maximum(pos - 1, 0)], vi[np.minimum(pos, len(vi) - 1)]
    out = values.copy(); out[ii] = out[np.where(np.abs(right - ii) < np.abs(ii - left), right, left)]
    return out


def fill_rotation_gaps(rotvec, valid, ts, max_gap=0.5):
    """SLERP gaps up to ``max_gap`` s between valid frames; longer gaps and edges hold the nearest valid frame."""
    from scipy.spatial.transform import Rotation, Slerp
    out = _nearest_valid(rotvec, valid)
    bad = np.flatnonzero(~valid)
    if not len(bad):
        return out
    for s, e in zip(bad[np.r_[True, np.diff(bad) > 1]], bad[np.r_[np.diff(bad) > 1, True]]):
        a, b = s - 1, e + 1
        if a < 0 or b >= len(valid) or not (valid[a] and valid[b]) or ts[b] - ts[a] > max_gap:
            continue
        for j in range(rotvec.shape[1]):
            out[s:e + 1, j] = Slerp(ts[[a, b]], Rotation.from_rotvec(rotvec[[a, b], j]))(ts[s:e + 1]).as_rotvec()
    return out


def smooth_rotations(rotvec, window=5, polyorder=2):
    """Savitzky-Golay filter on the 6D rotation representation, re-orthonormalised."""
    from scipy.signal import savgol_filter
    from scipy.spatial.transform import Rotation
    win = min(window, len(rotvec) if len(rotvec) % 2 else len(rotvec) - 1)
    if len(rotvec) < 3 or win <= polyorder:
        return rotvec.astype(np.float32, copy=True)
    m = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)
    six = savgol_filter(np.concatenate([m[..., :, 0], m[..., :, 1]], -1), win, polyorder, axis=0, mode="interp")
    a1, a2 = six[..., :3], six[..., 3:]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8)
    mats = np.stack([b1, b2, np.cross(b1, b2)], -1)
    return Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_rotvec().reshape(*six.shape[:-1], 3).astype(np.float32)


def clip_motion(raw: dict, hamer: dict | None, query_start: float, norm) -> tuple[np.ndarray, dict]:
    """Multi-HMR body + HaMeR fingers of the 4-s window -> 60 x 528 normalised judge features."""
    from ..features import clip_features, from_smplx
    ts = np.asarray(raw["timestamps"], np.float64); fps = float(1.0 / np.median(np.diff(ts)))
    first = int(np.searchsorted(ts - ts[0], query_start - 1e-6)); count = int(round(QUERY * fps)); last = first + count
    if last > len(ts):
        last = len(ts); first = max(0, last - count)
    if last - first < count:
        raise ValueError("query window shorter than 4 s")
    valid = np.asarray(raw["valid"], bool)[first:last]
    rot = np.asarray(raw["rotvec"], np.float32)[first:last].copy()
    info = {"hamer_left": 0.0, "hamer_right": 0.0}
    if hamer is not None:
        for side, sl in (("left", FINGERS_LEFT), ("right", FINGERS_RIGHT)):
            found = np.asarray(hamer[f"{side}_found"], bool)[first:last] & valid
            fingers = np.asarray(hamer[f"{side}_fingers"], np.float32)[first:last]
            if side == "left":
                fingers = fingers.copy(); fingers[..., 1:] *= -1.0      # HaMeR's left hand is a mirrored right hand
            rot[found, sl] = fingers[found]
            info[f"hamer_{side}"] = float(found.mean())
    bad = np.flatnonzero(~valid)
    if len(bad):
        runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
        if max(len(r) for r in runs) / fps > 0.5 or float(valid.mean()) < 0.99:
            raise ValueError("tracking gap exceeds the acceptance rule")
    sm = smooth_rotations(fill_rotation_gaps(rot, valid, ts[first:last]), 5, 2)
    sm[:, 22:52] = smooth_rotations(sm[:, 22:52], 9, 2)
    c = from_smplx(multihmr_to_smplx(sm), np.ones(len(sm), bool), fps=fps)
    if len(c.rot6d) != 60 or not c.valid.all():
        raise ValueError(f"expected 60 valid frames, got {len(c.rot6d)}")
    return clip_features(c, norm), info


def features(args):
    from ..features import Normalizer
    norm = Normalizer(args.normalization)
    ids, X, status = [], [], {}
    for r in select(args):
        d = args.out / "recon" / key(r["id"])
        try:
            raw = dict(np.load(d / "multihmr_raw.npz", allow_pickle=True))
            hamer = dict(np.load(d / "hamer_raw.npz")) if (d / "hamer_raw.npz").is_file() else None
            x, info = clip_motion(raw, hamer, float(raw["query_start"]), norm)
        except (OSError, ValueError) as e:
            status[r["id"]] = str(e); continue
        ids.append({"id": r["id"], **info}); X.append(x.astype(np.float16))
    name = args.set if not args.roles else f"{args.set}_{'_'.join(args.roles)}"
    (args.out / "features").mkdir(parents=True, exist_ok=True)
    np.save(args.out / "features" / f"{name}.npy", np.stack(X) if X else np.zeros((0, 60, 528), np.float16))
    write_jsonl(args.out / "features" / f"{name}.jsonl", ids)
    print(f"{len(ids)} clips -> {args.out / 'features' / name}.npy; {len(status)} rejected or missing")


# ------------------------------------------------------------------------------------------------------- text
def transcribe(args):
    """Whisper (openai-whisper, ``base``) word timestamps of each window, in window seconds."""
    import whisper
    model = whisper.load_model(args.whisper_model, device="cpu")
    out = args.out / "transcripts"; out.mkdir(parents=True, exist_ok=True)
    for r in select(args):
        crop_, dst = args.out / "crops" / f"{key(r['id'])}.mp4", out / f"{key(r['id'])}.json"
        if not crop_.is_file() or dst.is_file():
            continue
        q0 = float(json.loads(crop_.with_suffix(".json").read_text())["query_start_seconds_in_output"])
        res = model.transcribe(str(crop_), language="en", task="transcribe", word_timestamps=True, fp16=False,
                               verbose=False, condition_on_previous_text=False)
        words = []
        for seg in res.get("segments", []):
            for w in seg.get("words", []):
                tok, s = str(w.get("word", "")).strip(), float(w.get("start", 0.0)); e = float(w.get("end", s))
                if tok and 0.0 <= s <= e:
                    words.append({"word": tok, "start": round(max(s - q0, 0.0), 6), "end": round(min(e - q0, QUERY), 6)})
        words = [w for w in words if w["start"] < QUERY and w["end"] > 0.0]
        text = " ".join(w["word"] for w in words) if q0 > 0 else str(res.get("text", "")).strip()
        dst.write_text(json.dumps({"text": text, "words": words, "query_start_seconds_in_clip": q0}, indent=1))


def _norm(tok: str) -> str:
    return re.sub(r"[^a-z0-9']", "", tok.lower())


def recover_text(transcript: dict, word_form: str, s: float, e: float):
    """Marked utterance for a clip from its transcript and GRW's annotation (spoken form ``word_form`` at s..e).

    A: the spoken form is in the transcript -> mark the occurrence nearest the annotated time.
    B: otherwise replace the one word overlapping the annotated time most (or insert the form); the caller keeps such
       repairs only if forced alignment puts the word within 0.35 s of the annotated time (``verify_with_mfa``)."""
    words = [w for w in transcript.get("words", []) if w.get("start") is not None and str(w.get("word", "")).strip()]
    if not words or not str(transcript.get("text") or "").strip():
        return None, "empty_transcript"
    toks = [str(w["word"]).strip() for w in words]
    hits = [i for i, t in enumerate(toks) if _norm(t) == _norm(word_form)]
    if hits:
        i = min(hits, key=lambda k: abs(float(words[k]["start"]) - s))
        return " ".join(toks[:i] + ["<target>", toks[i], "</target>"] + toks[i + 1:]), "A_form_in_text"
    if not (-0.1 <= s < QUERY):
        return None, "annotated_time_outside_window"
    overlap = [min(float(w["end"]), e) - max(float(w["start"]), s) for w in words]
    best = int(np.argmax(overlap))
    if overlap[best] > -0.15:
        return " ".join(toks[:best] + ["<target>", word_form, "</target>"] + toks[best + 1:]), "B_replaced"
    pos = sum(1 for w in words if float(w["start"]) < s)
    return " ".join(toks[:pos] + ["<target>", word_form, "</target>"] + toks[pos:]), "B_inserted"


def verify_with_mfa(items: list[dict], work: Path, tol: float = 0.35, mfa: str = "mfa") -> dict:
    """Force-align each repaired sentence to its 4-s window; ok if the target word starts within ``tol`` s of ``s``.

    items: {key, audio (crop path), offset (window start in it), marked, word_form, s}."""
    corpus, out = work / "corpus", work / "aligned"
    shutil.rmtree(work, ignore_errors=True); corpus.mkdir(parents=True)
    for it in items:
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{it['offset']:.3f}", "-t", f"{QUERY}", "-i", str(it["audio"]),
                        "-vn", "-ac", "1", "-ar", "16000", str(corpus / f"{it['key']}.wav")], check=True)
        (corpus / f"{it['key']}.lab").write_text(" ".join(re.sub(r"</?target>", " ", it["marked"]).split()))
    subprocess.run([mfa, "align", "--clean", "--single_speaker", "--quiet", str(corpus.resolve()), "english_us_arpa",
                    "english_us_arpa", str(out.resolve())], check=True, capture_output=True, text=True)
    res = {}
    for it in items:
        grid = out / f"{it['key']}.TextGrid"
        if not grid.is_file():
            res[it["key"]] = False; continue
        tier = grid.read_text().split('name = "words"')[1].split("item [")[0]
        starts = [float(a) for a, _, w in re.findall(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "(.*?)"', tier)
                  if _norm(w.strip()) == _norm(it["word_form"])]
        res[it["key"]] = bool(starts) and abs(min(starts, key=lambda a: abs(a - it["s"])) - it["s"]) <= tol
    return res


def recover(args):
    """Recompute every clip's marked sentence from its transcript; writes text_recovered.jsonl and the agreement rate."""
    ann = annotations(args.annotations)
    rows, out, repairs = select(args), [], []
    for r in rows:
        tp = args.out / "transcripts" / f"{key(r['id'])}.json"
        if not tp.is_file():
            continue
        a = ann[(r["annotation"], r["fname"])]
        s = (float(a["speech_start"]) - float(a["target_start"])) / 25.0
        e = (float(a["speech_end"]) - float(a["target_start"])) / 25.0
        tr = json.loads(tp.read_text())
        marked, case = recover_text(tr, a["word_form"], s, e)
        if marked is None:
            continue
        row = {"id": r["id"], "text": f"target word: {r['word']}. utterance: {marked}", "case": case,
               "paper_text": r["text"]}
        if case.startswith("B_"):
            crop_ = args.out / "crops" / f"{key(r['id'])}.mp4"
            repairs.append({"key": key(r["id"]), "audio": crop_, "offset": tr["query_start_seconds_in_clip"],
                            "marked": marked, "word_form": a["word_form"], "s": s})
        out.append(row)
    ok = verify_with_mfa(repairs, args.out / "mfa_work", mfa=args.mfa) if repairs else {}
    out = [r for r in out if not r["case"].startswith("B_") or ok.get(key(r["id"]))]
    write_jsonl(args.out / "text_recovered.jsonl", out)
    same = sum(r["text"] == r["paper_text"] for r in out)
    print(f"{len(out)} sentences; {same} identical to the shipped text")


# -------------------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True, help="working folder (clips/, crops/, recon/, features/)")
    common.add_argument("--set", default="all", choices=["all", "benchmark", "judge_root", "official_test", "official_test_extra"],
                        help="benchmark = the source clips of the 606 benchmark windows")
    common.add_argument("--roles", nargs="*", help="e.g. fit inner_dev test official_test")
    common.add_argument("--shard", type=int, default=0)
    common.add_argument("--num-shards", type=int, default=1)
    p = sub.add_parser("download", parents=[common])
    p.add_argument("--cookies", type=Path, help="optional cookies.txt for YouTube bot checks (not shipped)")
    p.add_argument("--sleep", type=float, default=4.0)
    p.add_argument("--yt-dlp", default="yt-dlp")
    p.add_argument("--js-runtime", help="e.g. deno:/path/to/deno")
    p = sub.add_parser("crop", parents=[common])
    p.add_argument("--annotations", type=Path, required=True, help="the GRW repo's files/ folder (annotation CSVs)")
    for name in ("reconstruct", "hands"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--gpu", default="0")
        p.add_argument("--smplx-dir", type=Path, required=True, help="folder with smplx/SMPLX_NEUTRAL_2020.npz")
        if name == "reconstruct":
            p.add_argument("--multihmr", type=Path, required=True)
            p.add_argument("--dinov2", type=Path, required=True, help="facebookresearch/dinov2 checkout @ e1277af")
            p.add_argument("--ckpt-dir", type=Path, required=True, help="folder with multiHMR_672_L.pt")
        else:
            p.add_argument("--hamer", type=Path, required=True)
    p = sub.add_parser("features", parents=[common])
    p.add_argument("--normalization", type=Path, default=PKG / "data/normalization.npz")
    p = sub.add_parser("transcribe", parents=[common])
    p.add_argument("--whisper-model", default="base")
    p = sub.add_parser("recover-text", parents=[common])
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--mfa", default="mfa")
    a = ap.parse_args(argv)
    a.out = a.out.resolve()
    {"download": download, "crop": crop, "reconstruct": reconstruct, "hands": hands, "features": features,
     "transcribe": transcribe, "recover-text": recover}[a.cmd](a)


if __name__ == "__main__":
    main()
