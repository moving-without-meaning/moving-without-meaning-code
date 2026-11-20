"""Sentences as the judge reads them.

Every sentence has the form ``target word: <w>. utterance: ... <target> w </target> ...``. Before tokenising, the
sentence is lower-cased and stripped to letters, digits and apostrophes (``normalize_sentence``); the tags are then
removed and the character span of the marked word is kept, so that the judge knows which T5 tokens belong to it.
"""
from __future__ import annotations

import re

import numpy as np

OPEN, CLOSE = "<target>", "</target>"
_HEADER = re.compile(r"^\s*target\s+(?:word|phrase)\s*:\s*(.*?)\.\s*utterance\s*:\s*(.*)$", re.IGNORECASE | re.DOTALL)


def norm_word(w: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", str(w).lower()).split())


def marked_sentence(tokens: list[str], k: int, n: int = 1) -> str:
    """Sentence with tokens[k:k+n] marked, e.g. marked_sentence("a huge pile".split(), 1)."""
    w = " ".join(tokens[k:k + n])
    return f"target word: {w}. utterance: " + " ".join(tokens[:k] + [f"{OPEN} {w} {CLOSE}"] + tokens[k + n:])


def target_of(sentence: str) -> str:
    m = re.search(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE), sentence, re.IGNORECASE | re.DOTALL)
    return norm_word(m.group(1)) if m else ""


def normalize_sentence(text: str) -> str:
    def clean(s: str) -> str:
        s = s.replace(OPEN, " \x01 ").replace(CLOSE, " \x02 ").casefold()
        s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\x01\x02 ]+", " ", s)).strip()
        return s.replace("\x01", OPEN).replace("\x02", CLOSE)
    m = _HEADER.match(str(text))
    return f"target word: {clean(m.group(1))}. utterance: {clean(m.group(2))}" if m else clean(str(text))


def strip_tags(text: str) -> tuple[str, tuple[int, int]]:
    """Remove the tags; return the text and the character span of the marked word."""
    text = str(text); low = text.casefold()
    a, b = low.find(OPEN), low.find(CLOSE)
    if a >= 0 and b > a:
        inner = text[a + len(OPEN):b]
        start, end = a + len(inner) - len(inner.lstrip()), a + len(inner.rstrip())
        if end <= start:
            raise ValueError("empty marked word")
        return text[:a] + inner + text[b + len(CLOSE):], (start, end)
    m = re.search(r"target\s+word\s*:\s*([^.;,]+)", text, re.IGNORECASE)
    if m is None:
        s = text.strip()
        if not s:
            raise ValueError("empty sentence")
        return s, (0, len(s))
    start, end = m.span(1)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return text, (start, end)


def target_token_mask(offsets: np.ndarray, span: tuple[int, int], attention: np.ndarray) -> np.ndarray:
    s, e = span
    ok = (offsets[:, 1] > s) & (offsets[:, 0] < e) & (attention > 0) & (offsets[:, 1] > offsets[:, 0])
    return ok.astype(np.uint8)


def tokenize(tokenizer, sentences: list[str], max_length: int = 64, normalize: bool = True):
    """input ids, attention mask and marked-word mask (numpy, N x max_length)."""
    spans = [strip_tags(normalize_sentence(t) if normalize else t) for t in sentences]
    enc = tokenizer([c for c, _ in spans], padding="max_length", truncation=True, max_length=max_length,
                    return_offsets_mapping=True, return_tensors="np")
    tgt = np.stack([target_token_mask(o, sp, m) for o, (_, sp), m in
                    zip(enc["offset_mapping"], spans, enc["attention_mask"])])
    if (tgt.sum(1) == 0).any():
        bad = [sentences[i] for i in np.flatnonzero(tgt.sum(1) == 0)[:3]]
        raise ValueError(f"marked word truncated or missing in: {bad}")
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64), tgt
