import math

import torch

from aria.train import losses
from aria.model import SYMBOLS, Voice, encode, count_parameters, expand
from aria.synth import STEP


def test_encode():
    symbols, stresses, long_flags = encode(["|", "ˈa", "tː", "o", "?"])
    assert [SYMBOLS[s] for s in symbols] == ["|", "a", "t", "o", "?"]
    assert stresses == [0, 1, 0, 0, 0] and long_flags == [0, 0, 1, 0, 0]


def test_expand_repeats_each_phoneme_for_its_duration():
    h = torch.arange(3.0)[None, :, None].repeat(2, 1, 4)  # 2 sentences, 3 phonemes, 4 numbers each
    durations = torch.tensor([[1, 2, 0], [3, 0, 1]])
    output, mask = expand(h, durations)
    assert output.shape == (2, 4, 4)
    assert output[0, :, 0].tolist() == [0, 1, 1, 0] and mask[0].tolist() == [True, True, True, False]
    assert output[1, :, 0].tolist() == [0, 0, 0, 2]


def test_model_size():
    assert 4_000_000 < count_parameters(Voice())["total"] < 6_000_000


def fake_batch():
    symbols = torch.tensor([[1, 12, 9, 20, 1], [1, 15, 9, 1, 0]])
    durations = torch.tensor([[5, 10, 12, 8, 5], [4, 20, 10, 6, 0]])
    t = int(durations.sum(1).max())
    n = [int(d.sum()) for d in durations]
    return {
        "symbols": symbols, "stresses": torch.zeros_like(symbols), "long_flags": torch.zeros_like(symbols),
        "durations": durations, "f0": torch.full((2, t), 140.0), "voiced": torch.ones(2, t, dtype=torch.bool),
        "energy": torch.full((2, t), -30.0),
        "audio": [0.05 * torch.randn((k - 1) * STEP + 1) for k in n], "id": ["a", "b"],
    }  # fmt: skip


def test_a_training_step_brings_the_gradient_everywhere():
    model = Voice()
    p = losses(model, fake_batch(), "cpu", segment=30)
    assert all(torch.isfinite(v) for v in p.values())
    p["total"].backward()
    for name, part in [("encoder", model.encoder), ("durations", model.durations),
                        ("decoder A", model.decoder_a), ("decoder B", model.decoder_b)]:  # fmt: skip
        assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in part.parameters()), name


def test_speak_produces_audio():
    y = Voice().speak(["|", "tʃ", "ˈa", "o", "|"])
    assert y.ndim == 1 and torch.isfinite(y).all()


def test_evaluate_on_validation_clips():
    from aria.train import evaluate

    b = fake_batch()
    elements = []
    for i in range(2):
        n = int(b["durations"][i].sum())
        k = int((b["symbols"][i] != 0).sum())
        elements.append({
            "id": b["id"][i], "symbols": b["symbols"][i, :k], "stresses": b["stresses"][i, :k],
            "long_flags": b["long_flags"][i, :k], "durations": b["durations"][i, :k],
            "f0": torch.linspace(100, 180, n), "voiced": torch.ones(n, dtype=torch.bool),
            "energy": b["energy"][i, :n], "audio": b["audio"][i],
        })  # fmt: skip
    result = evaluate(Voice(), elements, "cpu")
    assert {"durations", "pitch", "sound", "pitch_range"} <= set(result)
    assert "pause_corr" in result  # "nan" here: the fake sentence has no punctuation
    assert all(v == v for k, v in result.items() if k not in ("pitch_range", "pause_corr"))  # no "nan"


def test_a_model_saved_earlier_loads_as_before():
    from dataclasses import asdict

    from aria.model import Config

    old = Voice(Config(n_cep=30, free_noise=False, pause_yes_no=False))
    saved = {k: v for k, v in asdict(old.c).items() if k not in ("n_cep", "free_noise", "pause_yes_no")}
    reloaded = Voice(Config.from_saved(saved))
    reloaded.load_state_dict(old.state_dict())  # same shapes: no error
    assert reloaded.c.n_cep == 30 and not reloaded.c.free_noise
    assert reloaded.speak(["|", "tʃ", "ˈa", "o", "|"]).ndim == 1


def test_the_model_plays_with_its_own_rules():
    """Same envelopes, voiced frames: with free noise the noise is full, without it a trickle."""
    from aria.model import Config

    f0, voiced = torch.full((40,), 130.0), torch.ones(40)
    cep = torch.zeros(40, 60)
    cep[:, 0] = -4.0
    off = cep.clone()
    off[:, 0] = -14.0  # the comb almost off: we only hear the noise
    free = Voice(Config(free_noise=True)).render(f0, voiced, off, cep)
    fixed = Voice(Config(free_noise=False)).render(f0, voiced, off, cep)
    assert free.pow(2).mean() > 100 * fixed.pow(2).mean()


def test_the_click_knob_gets_the_gradient():
    from aria.model import Config

    torch.manual_seed(0)
    with_it = Voice(Config(click=16)).train()
    assert with_it.c.click == 16 and with_it.envelope_head.out_features == 2 * with_it.c.n_cep + 16
    segments = []
    losses(with_it, fake_batch(), "cpu", segment=30, segments=segments)
    torch.stack([g.pow(2).sum() for g, _ in segments]).sum().backward()  # a loss on the wave, like the critics
    n = with_it.c.n_cep
    assert with_it.envelope_head.weight.grad[2 * n :].abs().sum() > 0


# --- pause yes/no -------------------------------------------------------------------------


def test_the_pause_disappears_or_stays_by_the_yes_no():
    from aria.model import Config

    model = Voice(Config(pause_yes_no=True)).eval()
    s, a, l = (torch.tensor([v]) for v in encode(["|", "tʃ", "ˈa", "o", ",", "b", "ˈɛ", "l", "|"]))
    with torch.no_grad():
        h, log_durations, mask = model.read(s, a, l)
        pauses = torch.tensor([[True, False, False, False, True, False, False, False, True]])
        model.durations.output.bias.fill_(2.0)  # every symbol would like to last about 6 frames
        model.durations.pause_output.bias.fill_(-50.0)  # "no, no pause"
        without_pause = model.predicted_durations(s, h, log_durations + 2.0, mask)
        model.durations.pause_output.bias.fill_(50.0)  # "yes, pause"
        with_pause = model.predicted_durations(s, h, log_durations + 2.0, mask)
    assert (without_pause[pauses] == 0).all() and (without_pause[~pauses] >= 1).all()
    assert (with_pause >= 1).all()


def test_the_gradient_reaches_the_pause_answer():
    from aria.model import Config

    model = Voice(Config(pause_yes_no=True))
    b = fake_batch()
    b["durations"][0, 0] = 0  # a missing pause: the yes/no must learn the "no"
    p = losses(model, b, "cpu", segment=30)
    assert "pauses" in p and torch.isfinite(p["pauses"])
    p["total"].backward()
    assert model.durations.pause_output.weight.grad.abs().sum() > 0


def test_a_model_without_pause_yes_no_stays_as_before():
    from aria.model import Config

    model = Voice(Config(pause_yes_no=False))
    assert model.durations.pause_output is None and "pauses" not in losses(model, fake_batch(), "cpu", segment=30)


# --- the melody painter -------------------------------------------------------------------


def test_the_painter_learns_together_with_the_model():
    model = Voice()
    p = losses(model, fake_batch(), "cpu", segment=30)
    assert "melody" in p and torch.isfinite(p["melody"])
    p["melody"].backward()
    assert model.painter.output.weight.grad.abs().sum() > 0
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in model.decoder_a.parameters())


def test_the_painter_draws_different_readings():
    model = Voice()
    phonemes = ["|", "tʃ", "ˈa", "o", ",", "k", "ˈo", "m", "e", "|", "v", "ˈa", "?"]
    a = model.speak(phonemes, melody="painter", seed=1)
    b = model.speak(phonemes, melody="painter", seed=2)
    assert len(a) == len(b) and not torch.allclose(a, b)
    assert torch.allclose(a, model.speak(phonemes, melody="painter", seed=1))  # same seed, same reading
    assert model.speak(phonemes, melody="mean").ndim == 1


def test_without_a_painter_a_clear_error():
    import pytest

    from aria.model import Config

    model = Voice(Config(generative_melody=False))
    with pytest.raises(ValueError, match="painter"):
        model.speak(["|", "tʃ", "ˈa", "o", "|"], melody="painter")


def test_the_tail_fades_out_the_last_sound():
    """With the tail, after the last sounding frame the loudness falls in a straight line (in dB)."""
    from aria.model import add_tail, last_sound

    T, Q = 30, 8
    f0, voiced = torch.full((T,), 120.0), torch.zeros(T)
    voiced[:20] = 1
    cep_a, cep_r = torch.full((T, Q), -20.0), torch.full((T, Q), -20.0)
    cep_a[:20, 0], cep_r[:20, 0] = -3.0, -6.0
    voiced[18:20], cep_r[18:20, 0] = 0, -17.0  # the model already "silences" the phoneme's last 2 frames
    end = last_sound(voiced, cep_a, cep_r, 20) + 1
    assert end == 18
    f0, voiced, cep_a, cep_r, _ = add_tail(f0, voiced, cep_a, cep_r, None, end, 8, db=40)
    drop = -torch.diff(cep_a[17:26, 0])
    assert torch.allclose(drop, torch.full((8,), 40 / 20 * math.log(10) / 8), atol=1e-5)
    assert voiced[17:26].all() and (cep_a[26:, 0] == -20).all()


def test_the_tail_lengthens_if_the_final_pause_is_short():
    from aria.model import add_tail

    T, Q = 10, 4
    v = [torch.ones(T), torch.ones(T), torch.zeros(T, Q), torch.zeros(T, Q)]
    f0, voiced, cep_a, cep_r, click = add_tail(*v, torch.zeros(T, 3), 9, 5)
    assert len(f0) == len(cep_a) == len(click) == 14


def test_an_old_italian_checkpoint_is_converted_on_load(tmp_path):
    """Models saved by the first versions of the code use Italian names: they load the same."""
    from aria.legacy import CHECKPOINT, CONFIG, WEIGHTS
    from aria.train import load

    torch.manual_seed(0)
    model = Voice()
    italian = {v: k for k, v in WEIGHTS.items()}
    old = {
        "modello": {".".join(italian.get(p, p) for p in k.split(".")): v for k, v in model.state_dict().items()},
        "passo": 7,
        "configurazione": {({v: k for k, v in CONFIG.items()}).get(k, k): v for k, v in model.config().items()},
    }
    assert set(old) <= set(CHECKPOINT) and "emb_simbolo.weight" in old["modello"]
    torch.save(old, tmp_path / "modello.pt")
    reloaded = load(tmp_path / "modello.pt")
    phonemes = ["|", "tʃ", "ˈa", "o", "|"]
    assert torch.allclose(reloaded.speak(phonemes), model.eval().speak(phonemes))


def test_an_exported_model_loads_and_speaks_the_same(tmp_path):
    from aria.model import Config
    from aria.train import export, load

    torch.manual_seed(0)
    model = Voice(Config(teacher=8, click=16)).eval()
    export(model, tmp_path / "voice.safetensors")
    assert (tmp_path / "voice.json").exists()
    reloaded = load(tmp_path / "voice.safetensors")
    phonemes = ["|", "tʃ", "ˈa", "o", "|"]
    assert torch.allclose(reloaded.speak(phonemes), model.speak(phonemes))



def test_freezing_the_prosody_leaves_only_the_sound_learning():
    from aria.model import Config
    from aria.train import PROSODY_PARTS, freeze_prosody

    model = Voice(Config(click=16, teacher=8))
    freeze_prosody(model)
    learning = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n.split(".")[0] for n, p in model.named_parameters() if not p.requires_grad}
    assert learning == {"prosody_input", "decoder_b", "envelope_head"}
    assert frozen == {part for part in PROSODY_PARTS if getattr(model, part, None) is not None}


def test_the_actresses_teach_only_the_acting():
    import random

    from aria.model import Config

    model = Voice(Config(emotion=4, emotion_film=True))
    batch = fake_batch() | {"emotion": torch.tensor([[0.0] * 4, [1.0, 0, 0, 0]]), "actress": torch.tensor([False, True])}
    # without the option the flag changes nothing
    random.seed(0), torch.manual_seed(0)
    plain = losses(model, {k: v for k, v in batch.items() if k != "actress"}, "cpu", segment=30)
    random.seed(0), torch.manual_seed(0)
    flagged = losses(model, batch, "cpu", segment=30)
    assert all(torch.allclose(plain[k], flagged[k]) for k in plain)
    # with it, clip b (an actress) gives no sound to the critics
    segments = []
    losses(model, batch, "cpu", segment=30, segments=segments, prosody_only_actresses=True)
    assert len(segments) == 1
    # a batch of only actresses: nothing reaches the sound part, but the acting still learns
    only = batch | {"actress": torch.tensor([True, True])}
    p = losses(model, only, "cpu", segment=30, prosody_only_actresses=True)
    assert all(torch.isfinite(v) for v in p.values())
    p["total"].backward()
    assert all(q.grad is None or q.grad.abs().sum() == 0 for q in model.envelope_head.parameters())
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in model.decoder_a.parameters())
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in model.durations.parameters())
