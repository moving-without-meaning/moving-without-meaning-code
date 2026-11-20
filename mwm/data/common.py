"""Small helpers shared by the data-preparation modules."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

PKG = Path(__file__).resolve().parents[2]
MANIFESTS = PKG / "data" / "manifests"


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows: Iterable[dict]) -> None:
    """Write JSON lines; ``.gz`` files are written with a fixed timestamp so reruns give identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    if path.suffix == ".gz":
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
            f.write(text)
    else:
        path.write_bytes(text)


def manifest(name: str) -> list[dict]:
    """A shipped manifest, e.g. ``manifest("grw_clips")`` reads ``data/manifests/grw_clips.jsonl.gz``."""
    return read_jsonl(MANIFESTS / f"{name}.jsonl.gz")


def ffmpeg(name: str = "ffmpeg") -> str:
    """Path of ffmpeg / ffprobe: ``$MWM_FFMPEG_DIR`` if set, else the one on PATH."""
    d = os.environ.get("MWM_FFMPEG_DIR")
    exe = str(Path(d) / name) if d else shutil.which(name)
    if not exe:
        raise SystemExit(f"{name} not found; install ffmpeg or set MWM_FFMPEG_DIR")
    return exe


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
