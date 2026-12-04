"""Emotions v2: 4 orthogonal axes, FiLM/AdaLN conditioning, frozen encoder, and CFG."""

import json

import pytest
import torch

from aria.dataset import read_manifest, write_manifest
from aria.emotion import AXES, EMOTIONS, TARGET_RMS_DB, class_index, label, merge, nearest, vector
from aria.model import Voice, is_emotion_param
from aria.train import freeze_encoder, losses, with_emotions
from tests.test_model import fake_batch

PHONEMES = ["|", "tʃ", "ˈa", "o", "!"]


def test_emotion_vectors_and_blends():
    assert len(AXES) == 4
    assert vector("joy") == EMOTIONS["joy"] == vector("Gioia") == (1.0, 0.0, 0.0, 0.0)
    assert vector("neutro") == EMOTIONS["neutral"] == (0.0, 0.0, 0.0, 0.0)
    assert vector("paura:0.7,tristezza:0.4") == (0.0, 0.0, 0.4, 0.7)
    assert vector("0.1, 0.2, 0.3, 0.4") == (0.1, 0.2, 0.3, 0.4)
    assert vector(None) is None
    assert nearest(vector("rabbia")) == "anger"
    assert nearest((0.1, 0.0, 0.2, 0.0)) == "neutral"
    assert class_index("neutral") == 0 and class_index("gioia") == 1 and class_index("paura") == 4
    assert TARGET_RMS_DB["anger"] > TARGET_RMS_DB["neutral"] > TARGET_RMS_DB["sadness"]
    with pytest.raises(ValueError):
        vector("0.1,0.2")


def _dataset(folder, ids, emotional=False):
    (folder / "raw").mkdir(parents=True)
    for sub in ("clip", "features", "teacher"):
        (folder / sub).mkdir()
        for i in ids:
            (folder / sub / f"{i}.x").write_text(i)
    write_manifest(folder, [{"id": i, "text": "Ciao.", "split": "train"} for i in ids])
    if emotional:
        with open(folder / "raw" / "check_log.jsonl", "w") as f:
            for n, i in enumerate(ids):
                f.write(json.dumps({"id": i, "emotion": ["joy", "fear"][n % 2], "origin": "emotion"}) + "\n")


def test_label_and_merge(tmp_path):
    _dataset(tmp_path / "neutral", ["s00001", "s00002"])
    (tmp_path / "neutral" / "stats.json").write_text('{"sr": 24000}')
    _dataset(tmp_path / "emo", [f"e{i:05d}" for i in range(1, 11)], emotional=True)
    label(tmp_path / "emo", n_validation=3)
    rows = read_manifest(tmp_path / "emo")
    assert sum(r["split"] == "validation" for r in rows) == 3 and {r["emotion"] for r in rows} == {"joy", "fear"}
    merge(tmp_path / "neutral", tmp_path / "emo", tmp_path / "both")
    both = read_manifest(tmp_path / "both")
    assert len(both) == 12 and both[0]["emotion"] == "neutral"
    assert (tmp_path / "both" / "clip" / "e00007.x").read_text() == "e00007"
    assert json.loads((tmp_path / "both" / "stats.json").read_text()) == {"sr": 24000}


def test_film_emotions_start_at_exact_identity_and_neutral_stays_identity():
    torch.manual_seed(0)
    old = Voice().eval()
    new = with_emotions(old).eval()
    assert new.c.emotion == 4 and new.c.emotion_film is True
    with torch.no_grad():
        y_old = old.speak(PHONEMES, seed=0)
        y_new_neu = new.speak(PHONEMES, seed=0, emotion=(0.0, 0.0, 0.0, 0.0))
        y_new_joy = new.speak(PHONEMES, seed=0, emotion=(1.0, 0.0, 0.0, 0.0))
    # Zero-initialized FiLM starts identical to the base model for ALL emotions
    assert torch.allclose(y_old, y_new_neu, atol=1e-5)
    assert torch.allclose(y_old, y_new_joy, atol=1e-5)
    # Even AFTER FiLM weights become non-zero, neutral=(0,0,0,0) STILL maps to exact identity!
    for name, p in new.named_parameters():
        if ".film" in name:
            torch.nn.init.normal_(p, std=0.2)
    with torch.no_grad():
        y_after_neu = new.speak(PHONEMES, seed=0, emotion=(0.0, 0.0, 0.0, 0.0))
    assert torch.allclose(y_old, y_after_neu, atol=1e-5)


def test_gradients_flow_to_film_and_frozen_encoder_stays_locked():
    model = with_emotions(Voice())
    freeze_encoder(model)
    b = fake_batch() | {
        "emotion": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "emotion_class": torch.tensor([1, 2], dtype=torch.long),
        "text_emotion": torch.tensor([True, False]),
    }
    p = losses(model, b, "cpu", segment=30, prosody_weight=3.0)
    assert "emotion" in p and torch.isfinite(p["total"])
    p["total"].backward()
    # Encoder is frozen
    assert all(q.grad is None for q in model.encoder.parameters())
    # FiLM layers and emotion_head receive gradients
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for n, q in model.named_parameters() if ".film" in n)
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in model.emotion_head.parameters())
    # No text_emotion clips -> no classification loss
    p2 = losses(model, b | {"text_emotion": torch.tensor([False, False])}, "cpu", segment=30)
    assert "emotion" not in p2


def test_speaking_with_film_and_cfg_intensity():
    torch.manual_seed(0)
    model = with_emotions(Voice())
    for name, p in model.named_parameters():
        if is_emotion_param(name):
            torch.nn.init.normal_(p, std=0.15)
    guess = model.emotion_of(PHONEMES)
    assert len(guess) == 4 and all(0.0 <= v <= 1.0 for v in guess)
    angry_10 = model.speak(PHONEMES, emotion=EMOTIONS["anger"], intensity=1.0)
    angry_16 = model.speak(PHONEMES, emotion=EMOTIONS["anger"], intensity=1.6)
    angry_00 = model.speak(PHONEMES, emotion=EMOTIONS["anger"], intensity=0.0)
    neutral = model.speak(PHONEMES, emotion=EMOTIONS["neutral"], intensity=1.0)
    assert torch.isfinite(angry_10).all() and torch.isfinite(angry_16).all()
    assert torch.allclose(angry_00, neutral, atol=1e-5)
    assert not (len(angry_10) == len(angry_16) and torch.allclose(angry_10, angry_16))
    # Painter with CFG works too
    painted = model.speak(PHONEMES, melody="painter", emotion=EMOTIONS["joy"], intensity=1.5, seed=1)
    assert torch.isfinite(painted).all()


def test_a_model_without_emotions_says_so():
    with pytest.raises(ValueError):
        Voice().speak(PHONEMES, emotion=EMOTIONS["joy"])
    assert Voice().emotion_of(PHONEMES) is None
