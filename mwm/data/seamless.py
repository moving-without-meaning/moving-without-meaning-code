"""Seamless Interaction: download, clip selection and judge features.

The paper uses the Grounded Gesture interactions of the official train split. In each, a participant reads prompt
sentences aloud and acts out the starred phrase ("Here's your list: ... *on top of* ..."). A clip is the 4 s of
SMPL-H motion centred on that phrase in the participant's own word-timed transcript. Three sets are shipped in
``data/manifests/seamless_clips.jsonl.gz``:

* ``development`` (12,419 clips, roles ``fit`` / ``inner_dev``): judge training and validation;
* ``sealed`` (2,497 clips, role ``sealed_unseen``): held-out participants and sessions, the benchmark references;
* ``no_gesture`` (1,167 clips): uninstructed mentions of a sealed phrase by a sealed participant (replies and
  comments between readings), the benchmark's no-gesture floor.

Development rows also carry ``judge_role``, the role the judge trainer used: ``inner_dev`` participants are split in
half by ``sha1("seamless:" + participant)`` into validation (``inner_dev``) and ``test``, and 90 clips reviewed by
hand for the word-swap study are ``review_test``.

Commands, in order::

    python -m mwm.data.seamless download --root SEAMLESS --audio   # arrays + transcripts, audio of benchmark tracks
    python -m mwm.data.seamless windows  --root SEAMLESS --out features/seamless

``python -m mwm.data.seamless select --root SEAMLESS --out manifest.jsonl.gz`` (after ``download --all-dyads``) re-runs the paper's selection from scratch (prompt alignment, speaker ownership audit, the
participant/session-disjoint split, clip location and the uninstructed mentions) on the 2,500 dyads of
``data/manifests/seamless_dyads.jsonl.gz`` and writes a manifest of the same form; with the official metadata files
of the pinned version it reproduces the shipped manifest exactly. How those 2,500 dyads were drawn from the release
is not rebuilt here; the dyad list is shipped instead.

Files follow the CDN layout: ``<root>/<label>/<split>/smplh/<array>/<file_id>.npy``,
``<root>/<label>/<split>/metadata/transcript/<file_id>.jsonl`` and ``<root>/<label>/<split>/audio/<file_id>.wav``.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import re
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..features import Normalizer, clip_features, from_smplh
from .common import MANIFESTS, PKG, manifest, read_jsonl, sha256_file, write_jsonl

CDN = "https://dl.fbaipublicfiles.com/seamless_interaction"
ASSETS = "https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/assets"
ASSET_SHA256 = {"filelist.csv": "e8ecdfd690286502193489b638208b70d1834dc3e25e2145050618e14dd568dc",
                "interactions.csv": "af692f173b346fb3c0985ecce64eb0f6602d7958d3fdd9139bc0a65971485318"}
ARRAYS = ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "is_valid")
FPS = 30.0
QUERY = 120                       # 4 s at 30 fps
SPLIT_SEED = 20260910
NORMALIZATION = PKG / "data/normalization.npz"

STAR = re.compile(r"\*([^*]+)\*")
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
LIST_MARKER = re.compile(r"here(?:'|\N{RIGHT SINGLE QUOTATION MARK}| i)s your list\s*:", re.IGNORECASE)
TERMINAL = re.compile(r"[.!?]+(?:[\"'\N{RIGHT SINGLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK})\]]*)$")


# ---------------------------------------------------------------------------------------------------- files
def track_files(root, label: str, split: str, file_id: str) -> dict[str, Path]:
    base = Path(root) / label / split
    out = {a: base / "smplh" / a / f"{file_id}.npy" for a in ARRAYS}
    out["transcript"] = base / "metadata" / "transcript" / f"{file_id}.jsonl"
    out["audio"] = base / "audio" / f"{file_id}.wav"
    return out


def _fetch(url: str, dest: Path, retries: int = 4) -> None:
    """Download one file through a ``.part`` file (resumed with a Range request) and check its length."""
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0
                total = have + int(r.headers["Content-Length"])
                with part.open("ab" if have else "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
            if part.stat().st_size != total:
                raise OSError(f"short download {part.stat().st_size} / {total}")
            part.rename(dest)
            return
        except OSError as e:
            if attempt + 1 == retries:
                raise OSError(f"{url}: {e}") from e
            time.sleep(2 * (attempt + 1))


def fetch_assets(root) -> dict[str, Path]:
    """The official filelist.csv and interactions.csv, checked against the versions the paper used."""
    out = {}
    for name, digest in ASSET_SHA256.items():
        p = Path(root) / "assets" / name
        _fetch(f"{ASSETS}/{name}", p)
        if sha256_file(p) != digest:
            print(f"warning: {p} differs from the version used in the paper (sha256 {digest[:12]}...)")
        out[name] = p
    return out


def benchmark_recordings() -> set[str]:
    """Tracks whose audio the benchmark's Seamless generator inputs are cut from (343 recordings)."""
    from ..benchmark import load
    return {w["input"]["recording"] for w in load()["windows"] if w["dataset"] == "seamless"}


def download(root, rows: list[dict], audio: bool = False, workers: int = 8) -> None:
    """Fetch the SMPL-H arrays and transcript of every track in ``rows``; with ``audio``, also the audio of the
    benchmark recordings among them."""
    tracks = sorted({(r["label"], r["split"], r["file_id"]) for r in rows})
    with_audio = benchmark_recordings() if audio else set()
    jobs = []
    for label, split, fid in tracks:
        files = track_files(root, label, split, fid)
        for n in ARRAYS + ("transcript",) + (("audio",) if fid in with_audio else ()):
            rel = files[n].relative_to(Path(root) / label / split).as_posix()
            jobs.append((f"{CDN}/{label}/{split}/{rel}", files[n]))
    todo = [j for j in jobs if not j[1].is_file()]
    print(f"{len(tracks)} tracks, {len(jobs)} files, {len(todo)} to fetch")
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(lambda j: _fetch(*j), todo), 1):
            if k % 500 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", flush=True)


def load_arrays(root, row: dict, mmap: bool = True) -> dict[str, np.ndarray]:
    files = track_files(root, row["label"], row["split"], row["file_id"])
    arrays = {a: np.load(files[a], mmap_mode="r" if mmap else None) for a in ARRAYS}
    if len({len(v) for v in arrays.values()}) != 1:
        raise ValueError(f"{row['file_id']}: SMPL-H arrays differ in length")
    return arrays


# ---------------------------------------------------------------------------------------------------- features
def window_features(arrays: dict, start: int, norm: Normalizer) -> np.ndarray:
    """120 source frames from ``start`` -> 60 x 528 normalised float16 judge input; every frame must be valid."""
    crop = slice(start, start + QUERY)
    c = from_smplh(arrays["global_orient"][crop], arrays["body_pose"][crop], arrays["left_hand_pose"][crop],
                   arrays["right_hand_pose"][crop], arrays["is_valid"][crop], fps=FPS, reject_invalid=True)
    return clip_features(c, norm).astype(np.float16)


def start_frame(row: dict) -> int:
    return int(round(float(row["window_start"]) * FPS))


def _windows_job(job):
    root, rows = job
    norm = Normalizer(NORMALIZATION)
    arrays = load_arrays(root, rows[0])
    return [window_features(arrays, start_frame(r), norm) for r in rows]


def windows(root, out, rows: list[dict] | None = None, workers: int = 8) -> None:
    """Judge features of every manifest clip, one ``seamless_<set>.npy`` (N x 60 x 528 float16) per set, in
    manifest order, with the matching ``seamless_<set>.jsonl``."""
    rows = manifest("seamless_clips") if rows is None else rows
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for set_ in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == set_]
        by_track = defaultdict(list)
        for i, r in enumerate(rs):
            by_track[r["file_id"]].append(i)
        order = list(by_track.values())
        X = np.lib.format.open_memmap(out / f"seamless_{set_}.npy", "w+", np.float16, (len(rs), 60, 528))
        with ProcessPoolExecutor(workers) as ex:
            for ix, xs in zip(order, ex.map(_windows_job, [(str(root), [rs[i] for i in ix]) for ix in order],
                                            chunksize=4)):
                for i, x in zip(ix, xs):
                    X[i] = x
        X.flush()
        write_jsonl(out / f"seamless_{set_}.jsonl", rs)
        print(f"{set_}: {len(rs)} clips -> {out / f'seamless_{set_}.npy'}")


# ---------------------------------------------------------------------------------------------------- transcripts
@dataclass(frozen=True)
class Word:
    text: str
    start: float | None
    end: float | None


@dataclass(frozen=True)
class Chunk:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    side: str
    sentence: str
    phrases: tuple[str, ...]
    sentence_tokens: tuple[str, ...]
    phrase_tokens: tuple[tuple[str, ...], ...]


def tokens(text: str) -> tuple[str, ...]:
    t = unicodedata.normalize("NFKC", text).lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return tuple(TOKEN.findall(t))


def norm_phrase(s: str) -> str:
    return " ".join(str(s).casefold().strip().split())


def _time(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x >= 0 else None


def read_words(path) -> list[Word]:
    """Words of a transcript file, utterances in start-time order; words without valid times keep their text."""
    utts = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            u = json.loads(line)
            if isinstance(u, dict) and isinstance(u.get("words"), list):
                s = _time(u.get("start"))
                utts.append((math.inf if s is None else s, n, u))
    words = []
    for _, _, u in sorted(utts, key=lambda x: (x[0], x[1])):
        for w in u["words"]:
            if not isinstance(w, dict) or not str(w.get("word", "")).strip():
                continue
            s, e = _time(w.get("start")), _time(w.get("end"))
            if s is None or e is None or e < s:
                s = e = None
            words.append(Word(str(w["word"]).strip(), s, e))
    return words


def chunks(words: list[Word], pause=0.6, min_seconds=1.0, max_seconds=15.0, min_words=4) -> list[Chunk]:
    """Split the transcript at terminal punctuation or pauses >= ``pause`` s; keep 1-15 s chunks of >= 4 words."""
    nxt, following = [None] * len(words), None
    for i in range(len(words) - 1, -1, -1):
        nxt[i] = following
        if words[i].start is not None:
            following = words[i].start
    groups, cur, last_end = [], [], None
    for i, w in enumerate(words):
        cur.append(w)
        if w.end is not None:
            last_end = w.end
        if TERMINAL.search(w.text) or (last_end is not None and nxt[i] is not None and nxt[i] - last_end >= pause):
            groups.append(cur); cur, last_end = [], None
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        timed = [w for w in g if w.start is not None]
        if not timed or len(g) < min_words:
            continue
        s, e = timed[0].start, timed[-1].end
        if min_seconds <= e - s <= max_seconds:
            out.append(Chunk(s, e, " ".join(w.text for w in g)))
    return out


# ---------------------------------------------------------------------------------------------------- prompts
def _alternatives(line: str) -> list[str]:
    parts = [p.strip() for p in line.split("/")]
    return parts if len(parts) > 1 and all(STAR.search(p) for p in parts) else [line.strip()]


def prompt_candidates(prompt_hash: str, side: str, text: str) -> list[Candidate]:
    """The starred sentences of one participant's prompt ("Here's your list: ...")."""
    m = LIST_MARKER.search(text or "")
    if m is None:
        return []
    out, seen = [], set()
    for li, raw in enumerate(text[m.end():].splitlines()):
        line = raw.strip().lstrip("-\N{BULLET} ")
        if not line or STAR.search(line) is None:
            continue
        for ai, alt in enumerate(_alternatives(line)):
            phrases = tuple(x.strip() for x in STAR.findall(alt) if x.strip())
            sentence = STAR.sub(lambda x: x.group(1), alt).strip().strip('"')
            st, pt = tokens(sentence), tuple(tokens(p) for p in phrases)
            if not st or not pt or any(not p for p in pt) or (st, pt) in seen:
                continue
            seen.add((st, pt))
            out.append(Candidate(f"{prompt_hash}:{side}:{li:02d}:{ai:02d}", side, sentence, phrases, st, pt))
    return out


def grounded_prompts(interactions_csv) -> dict[str, dict]:
    """prompt hash -> prompt texts of the Grounded Gesture interactions."""
    out = {}
    with open(interactions_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["interaction_type"].strip() == "grounded_gesture":
                h = re.sub(r"\D", "", r["prompt_hash"].strip()).zfill(8)
                out[h] = {s: r[f"participant_{s}_prompt_text"].strip() for s in ("a", "b")}
    return out


def _contains(toks, phrase) -> bool:
    w = len(phrase)
    return any(tuple(toks[i:i + w]) == tuple(phrase) for i in range(len(toks) - w + 1))


def align(chunk: Chunk, cands: list[Candidate], min_coverage=0.5, min_ratio=0.5, min_margin=0.1):
    """Best prompt sentence for a chunk that contains all its starred phrases, or None."""
    tt = tokens(chunk.text)
    scored = []
    for c in cands:
        if all(_contains(tt, p) for p in c.phrase_tokens):
            m = difflib.SequenceMatcher(a=c.sentence_tokens, b=tt, autojunk=False)
            cov = sum(b.size for b in m.get_matching_blocks()) / len(c.sentence_tokens)
            ratio = m.ratio()
            scored.append((0.7 * cov + 0.3 * ratio, cov, ratio, c))
    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], x[3].candidate_id))
    score, cov, ratio, c = scored[0]
    if cov < min_coverage or ratio < min_ratio:
        return None
    if len(scored) > 1 and score - scored[1][0] < min_margin:
        return None
    return c


def audit_track(words: list[Word], cands: list[Candidate]) -> tuple[str | None, list[dict]]:
    """Prompt-aligned chunks of one track and the prompt side they resolve to (None if none or ambiguous)."""
    matches = []
    for ch in chunks(words):
        c = align(ch, cands)
        if c is not None:
            matches.append({"start": round(ch.start, 6), "end": round(ch.end, 6), "side": c.side,
                            "candidate_id": c.candidate_id, "phrases": list(c.phrases)})
    sides = {m["side"] for m in matches}
    return (sides.pop() if len(sides) == 1 else None), matches


# ---------------------------------------------------------------------------------------------------- split
def _stable(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def components(dyads: list[dict]) -> list[dict]:
    """Dyads connected by a shared session or participant (a component never spans two roles)."""
    parent = {d["interaction"]: d["interaction"] for d in dyads}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    owner = {}
    for d in dyads:
        for key in [("session", d["session"])] + [("participant", t["participant"]) for t in d["tracks"]]:
            if key in owner:
                a, b = find(d["interaction"]), find(owner[key])
                if a != b:
                    keep, attach = sorted((a, b)); parent[attach] = keep
            else:
                owner[key] = d["interaction"]
    groups = defaultdict(list)
    for d in dyads:
        groups[find(d["interaction"])].append(d["interaction"])
    comps = [{"id": hashlib.sha256("\n".join(sorted(m)).encode()).hexdigest()[:16], "members": sorted(m)}
             for m in groups.values()]
    return sorted(comps, key=lambda c: c["id"])


def _subset(comps: list[dict], target: int, seed: int) -> set[str]:
    """Components (in a seeded order) whose sizes sum closest to ``target`` dyads (first subset found per sum)."""
    order = sorted(comps, key=lambda c: _stable(seed, c["id"]))
    reach = {0: ()}
    for i, c in enumerate(order):
        for tot, chosen in {t + len(c["members"]): ch + (i,) for t, ch in reach.items()}.items():
            reach.setdefault(tot, chosen)
    full = sum(len(c["members"]) for c in order)
    best = min((t for t in reach if 0 < t < full), key=lambda t: (abs(t - target), t > target, t))
    return {order[i]["id"] for i in reach[best]}


def assign_roles(dyads: list[dict], seed=SPLIT_SEED, inner_dev=0.15, sealed=0.15) -> dict[str, str]:
    """interaction -> fit / inner_dev / sealed_unseen, participant- and session-disjoint."""
    comps = components(dyads)
    total = sum(len(c["members"]) for c in comps)
    s = _subset(comps, round(total * sealed), seed + 1)
    d = _subset([c for c in comps if c["id"] not in s], round(total * inner_dev), seed + 2)
    return {m: ("sealed_unseen" if c["id"] in s else "inner_dev" if c["id"] in d else "fit")
            for c in comps for m in c["members"]}


# ---------------------------------------------------------------------------------------------------- clips
def locate(words: list[Word], chunk_start: float, chunk_end: float, phrase: str):
    """The single occurrence of ``phrase`` in the chunk -> (start, end, utterance with <target> tags)."""
    sel = [w for w in words if w.start is not None and w.start >= chunk_start - 1e-4 and w.end <= chunk_end + 1e-4]
    pt = tokens(phrase)
    if not pt:
        raise ValueError("empty phrase")
    flat, owner = [], []
    for i, w in enumerate(sel):
        t = tokens(w.text); flat += t; owner += [i] * len(t)
    hits = [i for i in range(len(flat) - len(pt) + 1) if tuple(flat[i:i + len(pt)]) == pt]
    if len(hits) != 1:
        raise ValueError(f"phrase occurs {len(hits)} times")
    a, b = owner[hits[0]], owner[hits[0] + len(pt) - 1]
    text = " ".join(("<target> " if i == a else "") + w.text + (" </target>" if i == b else "") for i, w in enumerate(sel))
    return sel[a].start, sel[b].end, text


def query_start(t0: float, t1: float, n_frames: int) -> int:
    """First source frame of the 4-s window centred on the phrase (shifted inside the track if needed)."""
    if n_frames < QUERY:
        raise ValueError("track shorter than 4 s")
    s = min(max(0, int(round((0.5 * (t0 + t1) - 2.0) * FPS))), n_frames - QUERY)
    if not (s / FPS <= t0 <= t1 <= (s + QUERY) / FPS):
        raise ValueError("phrase does not fit in 4 s")
    return s


def instructed_clips(track: dict, words: list[Word], matches: list[dict], arrays: dict, norm: Normalizer) -> list[dict]:
    """Manifest rows of one track: one clip per aligned chunk with a single starred phrase found exactly once."""
    rows = []
    n = len(arrays["is_valid"])
    for m in matches:
        if len(m["phrases"]) != 1:
            continue
        try:
            t0, t1, text = locate(words, m["start"], m["end"], m["phrases"][0])
            s = query_start(t0, t1, n)
            window_features(arrays, s, norm)
        except ValueError:
            continue
        phrase = m["phrases"][0].strip()
        ws = s / FPS
        rows.append({"id": hashlib.sha256(f"{track['file_id']}\n{m['candidate_id']}\n{t0:.6f}\n{t1:.6f}".encode()).hexdigest()[:24],
                     **track, "kind": "instructed", "window_start": round(ws, 6), "window_end": round((s + QUERY) / FPS, 6),
                     "target_text": phrase, "target_speech_start": round(t0 - ws, 6), "target_speech_end": round(t1 - ws, 6),
                     "target_absolute_start": round(t0, 6), "target_absolute_end": round(t1, 6),
                     "text_sentence": f"target phrase: {phrase}. utterance: {text}"})
    return rows


def _prompt_coverage(ctx, sent) -> float:
    m = difflib.SequenceMatcher(None, ctx, sent, autojunk=False)
    return sum(b.size for b in m.get_matching_blocks()) / len(sent)


def uninstructed_clips(track: dict, words: list[Word], vocab: dict, zones: list, prompts: dict, arrays: dict,
                       norm: Normalizer, pad=2.5, free=0.34) -> list[dict]:
    """Mentions of a sealed phrase that are not prompt readings: outside every aligned chunk +- ``pad`` s, and the
    +-6-token context covers < ``free`` of every prompt sentence of the release that contains the phrase."""
    flat = [(t, i) for i, w in enumerate(words) for t in tokens(w.text)]
    toks = [t for t, _ in flat]
    n = len(arrays["is_valid"])
    rows = []
    for phrase, seq in vocab.items():
        L = len(seq)
        for k in range(len(flat) - L + 1):
            if tuple(toks[k:k + L]) != tuple(seq):
                continue
            a, b = words[flat[k][1]].start, words[flat[k + L - 1][1]].end
            if a is None or b is None:
                continue
            mid = 0.5 * (a + b)
            if any(z0 - pad <= mid <= z1 + pad for z0, z1 in zones):
                continue
            ctx = toks[max(0, k - 6):min(len(toks), k + L + 6)]
            cov = max([_prompt_coverage(ctx, ps) for ps in prompts.get(phrase, [])] or [0.0])
            s = int(round((mid - 2.0) * FPS))
            if cov >= free or s < 0 or s + QUERY > n:
                continue
            try:
                window_features(arrays, s, norm)
            except ValueError:
                continue
            rows.append({**track, "kind": "uninstructed", "window_start": round(s / FPS, 4),
                         "window_end": round(s / FPS + 4.0, 4), "target_text": phrase, "mid": round(mid, 3),
                         "prompt_coverage": round(cov, 3)})
    return rows


def _track_info(d: dict, t: dict, label_split: dict) -> dict:
    label, split = label_split.get(t["file_id"], (d["label"], d["split"]))
    return {"file_id": t["file_id"], "label": label, "split": split, "participant": t["participant"],
            "session": d["session"], "interaction": d["interaction"]}


def _instructed_job(job):
    root, info, matches = job
    norm = Normalizer(NORMALIZATION)
    words = read_words(track_files(root, info["label"], info["split"], info["file_id"])["transcript"])
    return instructed_clips(info, words, matches, load_arrays(root, info), norm)


def _uninstructed_job(job):
    root, info, vocab, zones, prompts = job
    norm = Normalizer(NORMALIZATION)
    words = read_words(track_files(root, info["label"], info["split"], info["file_id"])["transcript"])
    return uninstructed_clips(info, words, vocab, zones, prompts, load_arrays(root, info), norm)


def select(root, dyads: list[dict], interactions_csv, filelist_csv=None, workers: int = 8) -> list[dict]:
    """Re-run the paper's clip selection on the given dyads; returns rows in the shipped manifest's form."""
    prompts_by_hash = grounded_prompts(interactions_csv)
    label_split = {}
    if filelist_csv:
        with open(filelist_csv, newline="", encoding="utf-8-sig") as f:
            label_split = {r["file_id"]: (r["label"], r["split"]) for r in csv.DictReader(f)}
    cands = {h: prompt_candidates(h, "a", p["a"]) + prompt_candidates(h, "b", p["b"]) for h, p in prompts_by_hash.items()}

    accepted, zones, all_tracks = [], defaultdict(list), []
    for d in dyads:
        res = []
        for t in d["tracks"]:
            info = _track_info(d, t, label_split)
            all_tracks.append(info)
            words = read_words(track_files(root, info["label"], info["split"], info["file_id"])["transcript"])
            side, matches = audit_track(words, cands[d["prompt_hash"]])
            zones[info["file_id"]] += [[m["start"], m["end"]] for m in matches]
            res.append((info, side, matches))
        if all(s is not None for _, s, _ in res) and {s for _, s, _ in res} == {"a", "b"}:
            accepted.append((d, res))
    roles = assign_roles([d for d, _ in accepted])
    print(f"{len(accepted)} of {len(dyads)} dyads accepted; roles {dict(Counter(roles.values()))}")

    jobs = [(str(root), {**info, "role": roles[d["interaction"]]}, m) for d, res in accepted for info, _, m in res]
    with ProcessPoolExecutor(workers) as ex:
        clips = [r for rs in ex.map(_instructed_job, jobs, chunksize=4) for r in rs]
    dev = sorted((r for r in clips if r["role"] != "sealed_unseen"), key=lambda r: r["id"])
    sealed = sorted((r for r in clips if r["role"] == "sealed_unseen"), key=lambda r: r["id"])
    for r in dev:
        r["set"] = "development"
    for r in sealed:
        r["set"] = "sealed"

    vocab = {}
    for r in sealed:
        vocab[norm_phrase(r["target_text"])] = tokens(r["target_text"])
        zones[r["file_id"]].append([r["target_absolute_start"], r["target_absolute_end"]])
    corpus = {c.sentence_tokens for cs in cands.values() for c in cs}
    prompts = {p: [list(s) for s in corpus if any(s[k:k + len(q)] == q for k in range(len(s) - len(q) + 1))]
               for p, q in vocab.items()}
    sealed_people = {r["participant"] for r in sealed}
    seen, ujobs = set(), []
    for info in all_tracks:
        if info["participant"] in sealed_people and info["file_id"] not in seen:
            seen.add(info["file_id"])
            ujobs.append((str(root), {**info, "role": "sealed_unseen"}, vocab, zones[info["file_id"]], prompts))
    with ProcessPoolExecutor(workers) as ex:
        neg = [r for rs in ex.map(_uninstructed_job, ujobs, chunksize=4) for r in rs]
    for i, r in enumerate(neg):
        r.update(id=f"uninstructed-{i:05d}", set="no_gesture")
    return dev + sealed + neg


# ---------------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mwm.data.seamless", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="fetch the SMPL-H arrays and transcripts of the manifest tracks")
    d.add_argument("--root", type=Path, required=True)
    d.add_argument("--audio", action="store_true", help="also fetch the audio of the benchmark recordings (for generator inputs)")
    d.add_argument("--sets", default="development,sealed,no_gesture")
    d.add_argument("--all-dyads", action="store_true", help="every track of the 2,500 dyads (needed by select)")
    d.add_argument("--workers", type=int, default=8)
    w = sub.add_parser("windows", help="judge features (60 x 528) of every manifest clip")
    w.add_argument("--root", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--manifest", type=Path, default=MANIFESTS / "seamless_clips.jsonl.gz")
    w.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("select", help="re-run the paper's clip selection from the dyad list")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True, help="output manifest (.jsonl or .jsonl.gz)")
    s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    if a.cmd == "download":
        sets = set(a.sets.split(","))
        rows = [r for r in manifest("seamless_clips") if r["set"] in sets]
        if a.all_dyads:
            fetch_assets(a.root)
            rows += [{"label": d["label"], "split": d["split"], "file_id": t["file_id"]}
                     for d in manifest("seamless_dyads") for t in d["tracks"]]
        download(a.root, rows, audio=a.audio, workers=a.workers)
    elif a.cmd == "windows":
        windows(a.root, a.out, read_jsonl(a.manifest), workers=a.workers)
    else:
        assets = fetch_assets(a.root)
        rows = select(a.root, manifest("seamless_dyads"), assets["interactions.csv"], assets["filelist.csv"], a.workers)
        write_jsonl(a.out, rows)
        print(f"{len(rows)} clips -> {a.out}: {dict(Counter(r['set'] for r in rows))}")


if __name__ == "__main__":
    main()
