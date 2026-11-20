"""Generator inputs for every benchmark window: 8 s of 16 kHz audio and a word-level TextGrid.

    python -m mwm.data.generator_inputs --grw-clips grw/ --seamless-root seamless/ --beat2-root BEAT2/ --out inputs/

The audio of a window is the 6 s of speech that start 0.975 s before the human clip, followed by 2 s of digital
silence (32-bit float WAV). The silence lets window-based generators produce motion up to the end of the scored
span: the judge scores generator time 0.975-4.975 s, the same 4 s as the human clip. The TextGrid holds the word
(and, where available, phone) intervals in the time of the 8-s audio, with one empty interval up to 8 s.

Sources
  GRW       the context clip and crop of each window from ``python -m mwm.data.grw download/crop``. The position of the
            crop inside the clip is measured by audio cross-correlation, as in the paper, and the audio is cut 0.975 s
            earlier. Word and phone times are the paper's (whisper-tiny.en + MFA on the cut audio), shipped in
            ``data/manifests/grw_benchmark_inputs.jsonl.gz``; ``--grw-asr`` recomputes them instead.
  Seamless  ``<root>/<label>/<split>/audio/<file>.wav`` and ``metadata/transcript/<file>.jsonl`` (the public CDN layout,
            ``python -m mwm.data.seamless download --audio``); a flat ``<root>/audio``, ``<root>/metadata/transcript``
            also works. Word times come from the release transcript.
  BEAT2     ``<root>/wave16k/<file>.wav`` and ``<root>/textgrid/<file>.TextGrid`` of BEAT2 English v2.0.0 (``<root>``
            is ``beat_english_v2.0.0`` or the folder holding it).

Audio of Seamless and BEAT2 windows and of GRW windows (given the same source clips) is sample-identical to the
paper's; the TextGrids are byte-identical.

Output: ``<out>/<window id>.wav``, ``<out>/<window id>.TextGrid`` and ``<out>/items.jsonl``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from .. import benchmark as BM
from .common import manifest, write_jsonl

PRE, SPEECH, PAD, SR = 0.975, 6.0, 2.0, 16000
TOTAL = SPEECH + PAD


def norm(w) -> str:
    return " ".join("".join(ch for ch in str(w).lower() if ch.isalnum() or ch in " '").split())


def write_textgrid(path, words, phones=None, xmax=TOTAL):
    """words / phones: [(start, end, text)] in crop seconds, clipped to the 6 s of speech; gaps become empty intervals."""
    import textgrid as tg
    g = tg.TextGrid(minTime=0.0, maxTime=xmax)
    for name, ivs in (("words", words), ("phones", phones if phones is not None else words)):
        t = tg.IntervalTier(name=name, minTime=0.0, maxTime=xmax); cur = 0.0
        for s, e, txt in ivs:
            s, e = max(round(s, 3), cur), min(round(e, 3), SPEECH)
            if e <= s:
                continue
            if s > cur:
                t.addInterval(tg.Interval(cur, s, ""))
            t.addInterval(tg.Interval(s, e, txt)); cur = e
        if cur < xmax:
            t.addInterval(tg.Interval(cur, xmax, ""))
        g.append(t)
    g.write(str(path))


def write_tiers(path, tiers, xmax=TOTAL):
    """Rewrite stored tiers ({name, xmax, intervals}) and extend every tier with one empty interval up to ``xmax``."""
    import textgrid as tg
    g = tg.TextGrid(minTime=0.0, maxTime=xmax)
    for tier in tiers:
        t = tg.IntervalTier(name=tier["name"], minTime=0.0, maxTime=xmax)
        t.intervals = [tg.Interval(s, e, txt) for s, e, txt in tier["intervals"]]
        if xmax > tier["xmax"]:
            t.intervals.append(tg.Interval(tier["xmax"], xmax, ""))
        g.append(t)
    g.write(str(path))


def read_tiers(path) -> list[dict]:
    import textgrid as tg
    g = tg.TextGrid.fromFile(str(path))
    return [{"name": t.name, "xmax": t.maxTime if t.maxTime is not None else t[-1].maxTime,
             "intervals": [[iv.minTime, iv.maxTime, iv.mark] for iv in t]} for t in g]


def crop_ivs(ivs, t0):
    return [(s - t0, e - t0, txt) for s, e, txt in ivs if e > t0 and s < t0 + SPEECH]


class Audio:
    """Mono 16-kHz float audio of a recording, loaded once."""

    def __init__(self):
        self.path, self.y = None, None

    def __call__(self, path) -> np.ndarray:
        if path != self.path:
            import soundfile as sf
            from scipy.signal import resample_poly
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            y = y.mean(1)
            if sr != SR:
                g = np.gcd(sr, SR); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
            self.path, self.y = path, y
        return self.y


def cut8(y: np.ndarray, t0: float) -> tuple[np.ndarray, float]:
    """6 s from ``t0`` (zero-filled past the file edges) + 2 s of silence; also returns the zero-filled seconds."""
    a, b = int(round(t0 * SR)), int(round((t0 + SPEECH) * SR))
    seg = np.zeros(b - a, np.float32)
    lo, hi = max(a, 0), min(b, len(y))
    seg[lo - a:hi - a] = y[lo:hi]
    return np.concatenate([seg, np.zeros(int(PAD * SR), np.float32)]), round(((lo - a) + (b - hi)) / SR, 3)


def seamless_paths(root: Path, rec: str) -> tuple[Path, Path]:
    for base in [root, *sorted(p for p in root.glob("*/*") if p.is_dir())]:
        wav, tr = base / "audio" / f"{rec}.wav", base / "metadata/transcript" / f"{rec}.jsonl"
        if wav.is_file() and tr.is_file():
            return wav, tr
    raise FileNotFoundError(f"Seamless audio/transcript for {rec} not found under {root}")


def seamless_words(path) -> list:
    words = []
    for seg in map(json.loads, open(path)):
        words += [(float(w["start"]), float(w["end"]), norm(w["word"])) for w in seg["words"]
                  if norm(w["word"]) and w.get("start") is not None and w.get("end") is not None]
    return words


def beat2_tiers(path) -> dict:
    import textgrid as tg
    g = tg.TextGrid.fromFile(str(path))
    return {t.name: [(iv.minTime, iv.maxTime, iv.mark.strip().lower()) for iv in t if iv.mark.strip()] for t in g}


def mocap_window(w, args, audio: Audio, out: Path) -> dict:
    """Seamless / BEAT2 window -> 8-s audio + TextGrid from the dataset's own word times."""
    inp = w["input"]; rec = inp["recording"]; t0 = inp["window_start_abs"] - PRE
    if w["dataset"] == "seamless":
        wav, tr = seamless_paths(Path(args.seamless_root), rec)
        words, phones = seamless_words(tr), None
    else:
        root = Path(args.beat2_root)
        root = root / "beat_english_v2.0.0" if (root / "beat_english_v2.0.0").is_dir() else root
        wav = root / "wave16k" / f"{rec}.wav"
        tiers = beat2_tiers(root / "textgrid" / f"{rec}.TextGrid")
        words, phones = tiers["words"], tiers.get("phones")
    y8, zero = cut8(audio(wav), t0)
    cw = crop_ivs(words, t0)
    write_textgrid(out / f"{w['id']}.TextGrid", cw, crop_ivs(phones, t0) if phones else None)
    return {"y": y8, "edge_zero_fill_s": zero,
            "transcript_text": " ".join(x for s, e, x in cw if s >= 0 and e <= SPEECH)}


def grw_window(w, row: dict, args, out: Path) -> dict:
    """GRW window -> 6 s cut 0.975 s before the crop (measured in the clip), padded to 8 s, + the stored TextGrid."""
    import soundfile as sf
    from . import grw
    clip, crop, q0 = grw.clip_files(Path(args.grw_clips), row["clip"])
    with tempfile.TemporaryDirectory() as tmp:
        wav6 = Path(tmp) / "speech.wav"
        grw.cut_generator_audio(clip, crop, q0, wav6)
        y, sr = sf.read(wav6, dtype="float32")
        if args.grw_asr:
            grw.align_words(wav6, Path(tmp) / "speech.TextGrid")
            tiers = read_tiers(Path(tmp) / "speech.TextGrid")
        else:
            tiers = row["tiers"]
    assert sr == SR
    y8 = np.concatenate([y, np.zeros(max(int(PAD * SR), int(TOTAL * SR) - len(y)), np.float32)])
    write_tiers(out / f"{w['id']}.TextGrid", tiers)
    return {"y": y8, "edge_zero_fill_s": 0.0, "transcript_text": w["input"]["source_words"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grw-clips", type=Path, help="output folder of `mwm.data.grw download` and `crop`")
    ap.add_argument("--seamless-root", type=Path)
    ap.add_argument("--beat2-root", type=Path, help="folder holding wave16k/ and textgrid/ of BEAT2 English v2.0.0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, default=BM.DEFAULT)
    ap.add_argument("--grw-asr", action="store_true", help="recompute GRW word times (whisper-tiny.en + MFA)")
    ap.add_argument("--ids", nargs="*", help="only these window ids")
    a = ap.parse_args(argv)
    import soundfile as sf
    roots = {"grw": a.grw_clips, "seamless": a.seamless_root, "beat2": a.beat2_root}
    datasets = [d for d in BM.DATASETS if roots[d]]
    if not datasets:
        ap.error("give at least one of --grw-clips, --seamless-root, --beat2-root")
    bench = BM.load(a.benchmark)
    windows = [w for w in bench["windows"] if w["dataset"] in datasets and (not a.ids or w["id"] in a.ids)]
    grw_rows = {r["id"]: r for r in manifest("grw_benchmark_inputs")} if "grw" in datasets else {}
    a.out.mkdir(parents=True, exist_ok=True)
    audio, items, failed = Audio(), [], []
    for w in sorted(windows, key=lambda w: (w["dataset"], w["input"]["recording"], w["id"])):
        try:
            r = grw_window(w, grw_rows[w["id"]], a, a.out) if w["dataset"] == "grw" else mocap_window(w, a, audio, a.out)
        except (FileNotFoundError, RuntimeError) as e:
            failed.append(w["id"]); print(f"skip {w['id']}: {e}"); continue
        sf.write(a.out / f"{w['id']}.wav", r["y"], SR, subtype="FLOAT")
        tt = w["input"]["target_time"]
        items.append({"id": w["id"], "dataset": w["dataset"], "word": w["word"], "audio": f"{w['id']}.wav",
                      "textgrid": f"{w['id']}.TextGrid", "audio_offset_seconds": PRE, "scored_seconds": [PRE, PRE + 4.0],
                      "target_interval": [round(tt[0] + PRE, 3), round(tt[1] + PRE, 3)] if tt else None,
                      "transcript_text": r["transcript_text"], "edge_zero_fill_s": r["edge_zero_fill_s"],
                      "audio_sha256": hashlib.sha256(r["y"].tobytes()).hexdigest()})
    items.sort(key=lambda x: x["id"])
    write_jsonl(a.out / "items.jsonl", items)
    print(f"{len(items)} windows -> {a.out}" + (f"; {len(failed)} skipped (missing sources)" if failed else ""))


if __name__ == "__main__":
    main()
