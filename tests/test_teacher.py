import pytest
import torch

from aria.dataset import sequence
from aria.teacher import SIZE, word_groups, words
from aria.model import Config, Voice, encode, count_parameters


def test_phoneme_groups_are_the_words():
    phonemes = ["|", "i", "l", "|", "ɡ", "ˈa", "tː", "o", ",", "d", "ˈo", "r", "m", "e", "|"]
    assert word_groups(phonemes) == [(1, 3), (4, 8), (9, 14)]


@pytest.mark.parametrize("text", [
    "Il gatto, l'acqua e anch'io.",
    "Il 15 marzo ho speso 34,50 euro!",
    "Nel weekend ho aggiornato il computer e il mouse.",
    "— Sto benone, signorina! — le rispondevo.",
])  # fmt: skip
def test_the_words_for_bert_are_the_models_words(text):
    phonemes = [str(f) for f in sequence(text)[0]]
    assert len(words(text)) == len(word_groups(phonemes))


def test_a_words_state_is_the_mean_of_its_phonemes():
    model = Voice(Config(teacher=SIZE))
    symbols = torch.tensor([encode(["|", "i", "l", "|", "ɡ", "ˈa", "tː", "o", ","])[0],
                            encode(["|", "s", "ˈi", "|", "|", "|", "|", "|", "|"])[0]])  # fmt: skip
    h = torch.arange(9.0)[None, :, None].repeat(2, 1, 3)
    states, existing = model.word_states(h, symbols)
    assert existing.tolist() == [[True, True], [True, False]]
    assert states[0, 0, 0] == pytest.approx(1.5) and states[0, 1, 0] == pytest.approx(5.5)
    assert states[1, 0, 0] == pytest.approx(1.5)


def test_the_teacher_teaches_the_encoder():
    from tests.test_model import fake_batch
    from aria.train import losses

    model = Voice(Config(teacher=SIZE))
    b = fake_batch()
    b["teacher"] = torch.randn(2, 3, SIZE)
    b["teacher_mask"] = torch.tensor([[True, True, True], [True, False, False]])
    p = losses(model, b, "cpu", segment=30)
    assert "teacher" in p and torch.isfinite(p["teacher"])
    p["teacher"].backward()
    assert model.to_teacher.weight.grad.abs().sum() > 0
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in model.encoder.parameters())


def test_no_vectors_no_teacher():
    from tests.test_model import fake_batch
    from aria.train import losses

    assert "teacher" not in losses(Voice(Config(teacher=SIZE)), fake_batch(), "cpu", segment=30)


def test_missing_vectors_stay_out_of_the_batch():
    from aria.train import collect

    def element(with_vectors):
        e = {k: torch.zeros(4, dtype=torch.long) for k in ("symbols", "stresses", "long_flags", "durations")}
        e |= {k: torch.zeros(10) for k in ("f0", "energy")} | {"voiced": torch.zeros(10, dtype=torch.bool)}
        e |= {"audio": torch.zeros(100), "id": "x"}
        if with_vectors:
            e["teacher"] = torch.ones(2, SIZE)
        return e

    b = collect([element(True), element(False)])
    assert b["teacher"].shape == (2, 2, SIZE)
    assert b["teacher_mask"].tolist() == [[True, True], [False, False]]


def test_the_teacher_is_not_counted_in_the_models_parameters():
    with_it, without_it = count_parameters(Voice(Config(teacher=SIZE))), count_parameters(Voice())
    assert with_it["total"] == without_it["total"] and "training only: to the teacher" in with_it
