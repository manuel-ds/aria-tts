"""The word emotion reader (aria.emotion_text): its recipe, its training, and the shipped weights.
demo/test/emotion.test.js checks that the page's JavaScript copy gives the same numbers."""

import math

import pytest

from aria.emotion_text import (CLASSES, FOLDER, TextEmotion, _key, default, exams, features, fnv1a, save, teacher_sentences, train,
                               training_sentences, words)


def test_hash_and_words_are_the_fixed_recipe():
    # FNV-1a 32 bit, the published constants: JavaScript must match these exactly
    assert fnv1a("") == 0x811C9DC5 and fnv1a("a") == 0xE40C292C and fnv1a("w:ciao") == 0x54534730
    assert words("Ciao!  L’Aquila è BELLA? Perché_no 3") == ["ciao", "!", "l", "aquila", "è", "bella", "?", "perché", "no", "3"]


def test_features_are_two_unit_halves():
    half = 64
    f = features("Che bella giornata, che bella!", half)
    assert f == features("che BELLA giornata ,  che bella !", half)  # case and spacing do not matter
    low = [v for k, v in f.items() if k < half]
    high = [v for k, v in f.items() if k >= half]
    assert low and high and max(f) < 2 * half
    assert math.isclose(sum(v * v for v in low), 1) and math.isclose(sum(v * v for v in high), 1)
    assert features("", half) == {}
    assert all(k < half for k in features("! ?", half))  # punctuation: words only, no pieces


def test_training_and_int8_weights_round_trip(tmp_path):
    data = [("che gioia evviva", 1), ("sono felicissima evviva", 1), ("basta sono furioso", 2), ("che rabbia basta", 2),
            ("mi manchi tanto", 3), ("che tristezza infinita", 3), ("ho paura del buio", 4), ("che spavento aiuto", 4),
            ("il treno parte alle nove", 0), ("la riunione è martedì", 0)]
    w, b = train(data, half=256, l2=1e-4, epochs=20)
    save(w, b, half=256, weights=tmp_path / "w.bin", meta_path=tmp_path / "w.json")
    reader = TextEmotion(tmp_path / "w.bin", tmp_path / "w.json")
    assert (tmp_path / "w.bin").stat().st_size == 2 * 256 * len(CLASSES)
    for text, y in data:
        p = reader.probs(text)
        assert max(p, key=p.get) == CLASSES[y], text
        assert math.isclose(sum(p.values()), 1, rel_tol=1e-5)
    assert reader.vector("evviva") == tuple(round(reader.probs("evviva")[c], 4) for c in ("joy", "anger", "sadness", "fear"))


def test_the_shipped_reader_reads_obvious_sentences():
    reader = default()
    cases = {
        "Sono due ore che aspetto, è inaccettabile!": "anger",
        "Evviva, abbiamo vinto la finale!": "joy",
        "Mi manchi tanto, da quando te ne sei andata è tutto vuoto.": "sadness",
        "Ho sentito un rumore in cantina, ho paura che ci sia qualcuno.": "fear",
        "Il treno parte alle nove dal binario tre.": "neutral",
        "Sono Aria, una voce italiana nata da zero.": "neutral",  # the demo's first sentence
        "Ti va di venire al mare con me domani mattina?": "neutral",  # the old head heard anger here
    }
    for text, emotion in cases.items():
        p = reader.probs(text)
        assert max(p, key=p.get) == emotion, (text, p)


@pytest.mark.skipif(not (FOLDER / "emotions/test.jsonl").exists(), reason="needs data/synthetic")
def test_exam_sentences_are_never_trained_on():
    held = {_key(t) for ex in exams().values() for t, _ in ex}
    assert held and not held & {_key(t) for t, _ in training_sentences()}
    taught = {_key(t) for t, _ in teacher_sentences()}  # the teacher's own sentences (distillation)
    assert not held & taught
