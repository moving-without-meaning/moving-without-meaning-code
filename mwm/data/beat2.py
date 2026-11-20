"""BEAT2: semantic-gesture labels, 4-s windows, sentences and judge features.

BEAT2 (English, v2.0.0) ships SMPL-X motion at 30 fps (``smplxflame_30``), word alignments (``textgrid``), 16-kHz
audio (``wave16k``), semantic gesture annotations (``sem``) and ``train_test_split.csv``. The paper used it as:

* labels: deictic, iconic and metaphoric segments are semantic gestures (positive); beats, no-gesture and habit
  segments are negative; ``need_cut`` regions are excluded;
* windows: one 4-s window per semantic segment, centred on its midpoint; negatives tile negative spans every 4 s
  and must not touch a semantic segment; no window may touch a ``need_cut`` region;
* judge training: positives of the train and additional splits (role ``fit``) and of the val split (role
  ``inner_dev``), speaker 2 held out; the sentence is every aligned word inside the window with the annotated
  word marked;
* test: every window of the test split (positives and negatives, all speakers), the marked word chosen from the
  alignment (the annotated phrase where it overlaps the stroke) with up to 30 words of context.

The exact windows of the paper are in ``data/manifests/beat2_clips.jsonl.gz``; ``windows`` rebuilds them from the
release and ``features`` turns manifest rows into judge inputs.

    python -m mwm.data.beat2 labels   --beat2-root BEAT2 --out beat2_segments.jsonl.gz
    python -m mwm.data.beat2 windows  --beat2-root BEAT2 --out beat2_windows.jsonl.gz
    python -m mwm.data.beat2 features --beat2-root BEAT2 --out features/beat2
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..features import FRAMES, Normalizer, clip_features, from_smplx
from .common import PKG, manifest, read_jsonl, write_jsonl

QUERY_S = 4.0
NEG_STRIDE_S = 4.0
HOLDOUT_SPEAKERS = {"2"}
FIT_SPLITS, DEV_SPLITS = {"train", "additional"}, {"val"}
TEST_CONTEXT_S, TEST_MAX_WORDS, TARGET_SEARCH_S = 6.0, 30, 6.0

CATEGORY_RE = re.compile(r"^(?:\d{2}_)?(nogesture|beat_align|deictic|iconic|metaphoric)(?:_([lmh]))?$")
POSITIVE = {"deictic", "iconic", "metaphoric"}
NEGATIVE = {"nogesture", "beat_align", "habit"}
# The paper read the label table with pandas, which turns these words into missing values (no annotated word).
_PANDAS_NA = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
              "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}


def english_root(root) -> Path:
    """Accept either the ``beat_english_v2.0.0`` folder or the folder that contains it."""
    root = Path(root)
    return root if (root / "sem").is_dir() else root / "beat_english_v2.0.0"


# ---------------------------------------------------------------- labels

def parse_sem(path: Path) -> list[dict]:
    """One BEAT2 ``sem/*.txt`` file -> labelled segments (start, end in seconds)."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.strip().split("\t")
        if len(parts) < 4:
            parts = line.strip().split()
        m = CATEGORY_RE.match(parts[0])
        if m:
            cat = m.group(1)
        elif parts[0] in ("habit", "need_cut"):
            cat = parts[0]
        else:
            raise ValueError(f"{path.name}: unknown category {parts[0]!r}")
        word = " ".join(parts[5:]) if len(parts) > 5 else ""
        rows.append({"file": path.stem, "category": cat, "start": float(parts[1]), "end": float(parts[2]),
                     "word": "" if word in _PANDAS_NA else word,
                     "label": 1 if cat in POSITIVE else 0 if cat in NEGATIVE else -1,
                     "gesture_type": cat if cat in POSITIVE else ("beat" if cat == "beat_align" else "none"),
                     "need_cut": cat == "need_cut"})
    return rows


def labels(root) -> list[dict]:
    """All segments of the files that have motion, with speaker id and official split."""
    root = english_root(root)
    split = {r["id"]: r["type"] for r in csv.DictReader(open(root / "train_test_split.csv"))}
    motion = {p.stem for p in (root / "smplxflame_30").glob("*.npz")}
    out = []
    for p in sorted((root / "sem").glob("*.txt")):
        if p.stem not in motion:
            continue
        for r in parse_sem(p):
            r["speaker_id"] = str(int(p.stem.split("_")[0]))
            r["official_split"] = split.get(p.stem)
            out.append(r)
    return out


# ---------------------------------------------------------------- windows

def _overlaps(qs, qe, spans) -> bool:
    return any(qs < e and s < qe for s, e in spans)


def motion_seconds(root) -> dict[str, float]:
    """Length of every motion file in seconds."""
    out = {}
    for p in sorted((english_root(root) / "smplxflame_30").glob("*.npz")):
        with np.load(p) as z:
            out[p.stem] = len(z["poses"]) / float(np.asarray(z["mocap_frame_rate"]).reshape(-1)[0])
    return out


def candidate_windows(segments: list[dict], seconds: dict[str, float]) -> list[dict]:
    """4-s windows per file. Windows are placed within the last annotated segment end, then kept only if they end
    inside the motion file (``seconds``: motion length per file)."""
    by_file = defaultdict(list)
    for r in segments:
        by_file[r["file"]].append(r)
    out = []
    for f in sorted(by_file):
        g = by_file[f]
        file_end = max(r["end"] for r in g)
        pos = [(r["start"], r["end"]) for r in g if r["label"] == 1]
        cut = [(r["start"], r["end"]) for r in g if r["need_cut"]]
        base = {"recording": f, "speaker_id": g[0]["speaker_id"], "official_split": g[0]["official_split"]}
        for r in g:
            if r["label"] != 1:
                continue
            mid = (r["start"] + r["end"]) / 2
            qs = min(max(0.0, mid - QUERY_S / 2), max(0.0, file_end - QUERY_S))
            if not _overlaps(qs, qs + QUERY_S, cut):
                out.append({**base, "window_start": round(qs, 3), "window_end": round(qs + QUERY_S, 3), "label": 1, "gesture_type": r["gesture_type"],
                            "gesture": (r["start"], r["end"]), "annotated_word": r["word"]})
        for r in g:
            if r["label"] != 0:
                continue
            qs = r["start"]
            while qs + QUERY_S <= min(r["end"], file_end):
                if not _overlaps(qs, qs + QUERY_S, cut) and not _overlaps(qs, qs + QUERY_S, pos):
                    out.append({**base, "window_start": round(qs, 3), "window_end": round(qs + QUERY_S, 3), "label": 0, "gesture_type": r["gesture_type"],
                                "gesture": None, "annotated_word": ""})
                qs += NEG_STRIDE_S
    return [w for w in out if w["window_end"] <= seconds[w["recording"]]]


_INTERVAL = re.compile(r"intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = \"([^\"]*)\"")
_NUM = re.compile(r"(-?\d+\.?\d*)")


def words_original_case(path: Path) -> list[tuple[float, float, str]]:
    """Non-empty intervals of the ``words`` tier, as written (used for the training sentences)."""
    text = path.read_text(errors="replace")
    start = text.find('name = "words"')
    if start < 0:
        return []
    nxt = text.find("item [2]", start)
    body = text[start:nxt if nxt > 0 else len(text)]
    return [(float(lo), float(hi), w.strip()) for lo, hi, w in _INTERVAL.findall(body) if w.strip()]


def words_casefold(path: Path) -> list[tuple[float, float, str]]:
    """Non-empty intervals of the ``words`` tier, casefolded (used for the test sentences)."""
    out, in_words, xmin, xmax = [], False, None, None
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if s.startswith('name = "'):
            in_words = s == 'name = "words"'
            continue
        if not in_words:
            continue
        if s.startswith("xmin = "):
            m = _NUM.search(s); xmin = float(m.group(1)) if m else None
        elif s.startswith("xmax = "):
            m = _NUM.search(s); xmax = float(m.group(1)) if m else None
        elif s.startswith("text = "):
            t = s[len('text = "'):].rstrip('"').strip()
            if t and xmin is not None and xmax is not None and xmax > xmin:
                out.append((xmin, xmax, t.casefold()))
            xmin = xmax = None
    return out


def training_sentence(tier, ws, we, target, gesture_mid) -> str:
    """Every word inside the window; the occurrence of the target nearest the stroke is marked.

    If the target is not spoken inside the window it is appended, marked, after the window's words."""
    inside = [(lo, hi, w) for lo, hi, w in tier if hi > ws and lo < we]
    if not inside:
        return f"<target> {target} </target>"
    tokens = target.lower().split()
    pieces = [w for _, _, w in inside]
    cands = [i for i, (_, _, w) in enumerate(inside) if w.lower().strip(".,!?") == tokens[0]]
    if not cands:
        return f"{' '.join(pieces)} <target> {target} </target>"
    best = min(cands, key=lambda i: abs((inside[i][0] + inside[i][1]) / 2 - gesture_mid))
    span = 1
    for k, tok in enumerate(tokens[1:], start=1):
        if best + k < len(pieces) and pieces[best + k].lower().strip(".,!?") == tok:
            span = k + 1
        else:
            break
    hi = min(best + span, len(pieces))
    return " ".join(pieces[:best] + ["<target>"] + pieces[best:hi] + ["</target>"] + pieces[hi:])


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _pick_target(words, gesture, annotated, ws, we):
    """Word span (lo, hi) to mark in a test window: the annotated phrase overlapping (or near) the stroke, else the
    word with the largest stroke overlap, else the word nearest the window centre."""
    tokens = annotated.casefold().split()
    if tokens:
        ref = gesture or (ws, we)
        over, near = [], []
        n = len(tokens)
        for i in range(len(words) - n + 1):
            if [w[2] for w in words[i:i + n]] != tokens:
                continue
            a, b = words[i][0], words[i + n - 1][1]
            share = _overlap(a, b, *ref)
            if share > 0:
                over.append((share, i))
            elif max(ref[0] - b, a - ref[1]) <= TARGET_SEARCH_S:
                near.append((max(ref[0] - b, a - ref[1]), i))
        if over:
            i = max(over)[1]; return i, i + n
        if near:
            i = min(near)[1]; return i, i + n
    if gesture:
        scored = [(_overlap(w[0], w[1], *gesture), i) for i, w in enumerate(words)]
        scored = [s for s in scored if s[0] > 0]
        if scored:
            i = max(scored)[1]; return i, i + 1
    centre = 0.5 * (ws + we)
    inside = [(abs(0.5 * (w[0] + w[1]) - centre), i) for i, w in enumerate(words) if w[0] < we and w[1] > ws]
    if not inside:
        return None, None
    i = min(inside)[1]
    return i, i + 1


def test_sentence(words, gesture, annotated, ws, we):
    """(marked word, sentence, word start, word end) for a test window, or None if no word is inside."""
    lo, hi = _pick_target(words, gesture, annotated, ws, we)
    if lo is None:
        return None
    centre = 0.5 * (ws + we)
    ctx = [i for i, w in enumerate(words) if w[1] > centre - TEST_CONTEXT_S and w[0] < centre + TEST_CONTEXT_S]
    ctx = ctx or list(range(lo, hi))
    c0, c1 = min(ctx + [lo]), max(ctx + [hi - 1]) + 1
    while c1 - c0 > TEST_MAX_WORDS:
        if lo - c0 >= c1 - hi:
            c0 += 1
        else:
            c1 -= 1
    target = " ".join(w[2] for w in words[lo:hi])
    pre, post = " ".join(w[2] for w in words[c0:lo]), " ".join(w[2] for w in words[hi:c1])
    utt = " ".join(p for p in (pre, f"<target> {target} </target>", post) if p)
    return target, f"target word: {target}. utterance: {utt}", words[lo][0], words[hi - 1][1]


def _crop_bounds(n_frames: int, fps: float, window_start: float) -> tuple[int, int]:
    """Frames of a 4-s window; a window running past the motion end is shifted back to fit."""
    span = int(round(QUERY_S * fps))
    if n_frames < span:
        raise ValueError(f"clip shorter than {QUERY_S} s")
    begin = max(0, min(int(round(window_start * fps)), n_frames - span))
    return begin, begin + span


def build_windows(root) -> list[dict]:
    """The paper's judge-training and test windows, rebuilt from the BEAT2 release (same rows, order and text).

    Training windows (roles ``fit`` / ``inner_dev``) carry the annotated stroke as ``gesture_time``; test windows
    (role ``test``) carry the marked word's time as ``target_time``. Times are seconds inside the window."""
    root = english_root(root)
    wins = candidate_windows(labels(root), motion_seconds(root))
    rows, tg_cache = [], {}

    def tier(rec, fn):
        key = (rec, fn.__name__)
        if key not in tg_cache:
            p = root / "textgrid" / f"{rec}.TextGrid"
            tg_cache[key] = fn(p) if p.is_file() else []
        return tg_cache[key]

    for w in wins:
        ws, we, rec = w["window_start"], w["window_end"], w["recording"]
        split = w["official_split"]
        if (w["label"] == 1 and w["annotated_word"] and w["speaker_id"] not in HOLDOUT_SPEAKERS
                and split in FIT_SPLITS | DEV_SPLITS):
            target, (gs, ge) = w["annotated_word"], w["gesture"]
            t = tier(rec, words_original_case)
            sent = training_sentence(t, ws, we, target, (gs + ge) / 2) if t else f"<target> {target} </target>"
            rows.append({"id": f"beat2/{rec}/{int(round(ws * 1000)):08d}", "recording": rec,
                         "speaker_id": w["speaker_id"], "split": split,
                         "role": "fit" if split in FIT_SPLITS else "inner_dev", "window_start": ws,
                         "target_word": target, "text_sentence": f"target word: {target}. utterance: {sent}",
                         "label": 1, "gesture_type": w["gesture_type"],
                         "gesture_time": [gs - ws, ge - ws], "target_time": None})
    test = []
    for w in wins:
        if w["official_split"] != "test":
            continue
        ws, we, rec = w["window_start"], w["window_end"], w["recording"]
        words = tier(rec, words_casefold)
        got = test_sentence(words, w["gesture"], w["annotated_word"], ws, we) if words else None
        if got is None:
            continue
        target, sent, ts, te = got
        test.append({"id": f"beat2test/{rec}/{int(round(ws * 1000)):08d}", "recording": rec,
                     "speaker_id": w["speaker_id"], "split": "test", "role": "test", "window_start": ws,
                     "target_word": target, "text_sentence": sent, "label": w["label"],
                     "gesture_type": w["gesture_type"],
                     "gesture_time": [w["gesture"][0] - ws, w["gesture"][1] - ws] if w["gesture"] else None,
                     "target_time": [round(ts - ws, 3), round(te - ws, 3)]})
    test.sort(key=lambda r: r["recording"])
    seen = Counter()
    for r in rows + test:                    # two segments can share a window start; later ones get a suffix
        seen[r["id"]] += 1
        if seen[r["id"]] > 1:
            r["id"] += f"-{seen[r['id']]}"
    return rows + test


# ---------------------------------------------------------------- features

class _Motion:
    """Caches the last BEAT2 motion file read."""

    def __init__(self, root: Path):
        self.root, self.key, self.pose, self.fps = root, None, None, None

    def __call__(self, rec: str):
        if rec != self.key:
            with np.load(self.root / "smplxflame_30" / f"{rec}.npz", allow_pickle=False) as z:
                self.pose = np.asarray(z["poses"], np.float32)
                self.fps = float(np.asarray(z["mocap_frame_rate"]).reshape(-1)[0])
            self.key = rec
        return self.pose, self.fps


def window_features(motion: _Motion, row: dict, norm: Normalizer) -> np.ndarray:
    """One manifest row -> 60 x 528 normalised judge input."""
    pose, fps = motion(row["recording"])
    a, b = _crop_bounds(len(pose), fps, float(row["window_start"]))
    c = from_smplx(pose[a:b], np.ones(b - a, bool), fps=fps, reject_invalid=True)
    if len(c.rot6d) != FRAMES:
        raise ValueError(f"{row['id']}: expected {FRAMES} frames")
    return clip_features(c, norm)


def build_features(root, rows: list[dict], norm: Normalizer) -> np.ndarray:
    motion = _Motion(english_root(root))
    return np.stack([window_features(motion, r, norm) for r in rows]).astype(np.float16)


# ---------------------------------------------------------------- CLI

def _compare(built: list[dict], shipped: list[dict]) -> None:
    keys = ("id", "role", "target_word", "text_sentence", "label", "target_time")
    a, b = {r["id"]: r for r in built}, {r["id"]: r for r in shipped}
    same = sum(all(a[i].get(k) == b[i].get(k) for k in keys) for i in a.keys() & b.keys())
    print(f"rebuilt {len(a)} windows, shipped {len(b)}: {len(a.keys() & b.keys())} shared ids, "
          f"{same} identical in {', '.join(keys)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("labels", help="parse the semantic annotations into a segment table")
    lb.add_argument("--beat2-root", required=True)
    lb.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("windows", help="rebuild the window list from the BEAT2 release and compare to the shipped one")
    w.add_argument("--beat2-root", required=True)
    w.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("features", help="judge features for manifest rows")
    f.add_argument("--beat2-root", required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--manifest", type=Path, help="default: the shipped data/manifests/beat2_clips.jsonl.gz")
    f.add_argument("--roles", default="fit,inner_dev,test")
    f.add_argument("--normalization", type=Path, default=PKG / "data/normalization.npz")
    a = ap.parse_args(argv)
    if a.cmd == "labels":
        rows = labels(a.beat2_root)
        write_jsonl(a.out, rows)
        print(f"{len(rows)} segments -> {a.out}")
    elif a.cmd == "windows":
        rows = build_windows(a.beat2_root)
        write_jsonl(a.out, rows)
        _compare(rows, manifest("beat2_clips"))
    else:
        rows = read_jsonl(a.manifest) if a.manifest else manifest("beat2_clips")
        roles = set(a.roles.split(","))
        rows = [r for r in rows if r["role"] in roles]
        a.out.mkdir(parents=True, exist_ok=True)
        np.save(a.out / "motion.npy", build_features(a.beat2_root, rows, Normalizer(a.normalization)))
        write_jsonl(a.out / "manifest.jsonl", rows)
        print(f"{len(rows)} windows -> {a.out}")


if __name__ == "__main__":
    main()
