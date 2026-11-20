"""Core checks: features, sentences, scoring, the benchmark file and (with weights and a GPU) the released judge."""
from pathlib import Path

import numpy as np
import pytest

from mwm import benchmark as BM
from mwm.features import FEATURE_DIM, Normalizer, clip_features, from_smplh, from_smplx, with_velocity
from mwm.scoring import ser, winrate
from mwm.text import marked_sentence, normalize_sentence, strip_tags, target_of

ROOT = Path(__file__).resolve().parents[1]


def test_still_pose_has_zero_velocity():
    c = from_smplx(np.zeros((120, 165)), fps=30.0)
    assert c.rot6d.shape == (60, 264) and c.valid.all()
    v = with_velocity(c)
    assert v.shape == (60, FEATURE_DIM) and np.abs(v[:, 264:]).max() == 0


def test_smplx_and_smplh_agree():
    rng = np.random.default_rng(1)
    pose = 0.3 * rng.standard_normal((60, 55, 3))
    x = from_smplx(pose.reshape(60, -1), fps=15.0)
    body = pose[:, 1:22]; left = pose[:, 25:40]; right = pose[:, 40:55]
    h = from_smplh(pose[:, 0], body, left, right, fps=15.0)
    np.testing.assert_allclose(x.rot6d, h.rot6d, atol=1e-6)


def test_root_is_relative_to_first_frame():
    pose = np.zeros((60, 165)); pose[:, :3] = [0.0, 1.0, 0.0]
    c = from_smplx(pose, fps=15.0)
    np.testing.assert_allclose(c.rot6d[:, :6], [[1, 0, 0, 0, 1, 0]] * 60, atol=1e-6)


def test_clip_features_shape():
    x = clip_features(from_smplx(np.zeros((100, 165)), fps=25.0), Normalizer(ROOT / "data/normalization.npz"))
    assert x.shape == (60, FEATURE_DIM) and np.isfinite(x).all()


def test_sentences():
    s = marked_sentence("It was a HUGE house!".split(), 3)
    assert target_of(s) == "huge"
    n = normalize_sentence(s)
    assert n == "target word: huge. utterance: it was a <target> huge </target> house"
    text, (a, b) = strip_tags(n)
    assert text[a:b] == "huge"


def test_winrate_and_ser():
    assert winrate(0.5, [0.1, 0.5, 0.9]) == pytest.approx(0.5)
    assert ser(0.5) == pytest.approx(1500)
    assert ser(10 / 11) == pytest.approx(1900)


def test_benchmark_file():
    b = BM.load()
    counts = {d: sum(w["dataset"] == d for w in b["windows"]) for d in BM.DATASETS}
    assert counts == {"grw": 606, "seamless": 1099, "beat2": 443}
    for w in b["windows"]:
        c = w["candidates"][0]
        assert c["word"] == w["word"] and len(c["foils"]) == 40 and len(c["ref_scores"]) >= 8


@pytest.mark.skipif(not (ROOT / "weights/judge-s1.pt").exists(), reason="judge weights not downloaded")
def test_released_judge_regression():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from mwm.judge import Ensemble
    rng = np.random.default_rng(0)
    X = (0.5 * rng.standard_normal((2, 60, 528))).astype(np.float32)
    S = ["target word: huge. utterance: the house was <target> huge </target> and old",
         "target word: below. utterance: it is right <target> below </target> the window",
         "target word: tiny. utterance: a <target> tiny </target> cup of tea"]
    p = Ensemble.from_dir(ROOT / "weights", "cuda").pooled(X, S, [[1.0, 1.4], [2.0, 2.3]])
    expected = [[0.037396, 0.369847, 0.153108], [0.134147, 0.383526, 0.236842]]
    np.testing.assert_allclose(p, expected, atol=2e-4)
