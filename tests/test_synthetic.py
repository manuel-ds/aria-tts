"""Generating the synthetic dataset: regenerates wrong sentences, discards the worst, resumes."""

import json

import numpy as np

from aria import audio
from aria.synthetic import SR, letter_error, common_voice_sentences, template_sentences, generate, read_jsonl, write_sentences


def test_the_error_considers_written_and_normalized_text():
    assert letter_error("Ho 3 gatti.", "Ho tre gatti.", "ho 3 gatti") == 0
    assert letter_error("Ho 3 gatti.", "Ho tre gatti.", "ho tre gatti") == 0
    assert letter_error("Ho tre gatti.", "Ho tre gatti.", "ho tre gatto") > 0


class FakeSpeaker:
    """Says every sentence with a tone; it always gets sentences with "rotta" (broken) wrong,
    and those with "capricciosa" (fickle) only at the first attempt (seed < 1000)."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, seed=0):
        self.calls.append((list(texts), seed))
        waves = [0.1 * np.sin(np.arange(SR // 2) / 10).astype(np.float32) for _ in texts]
        self.last_ones = [(t, seed) for t in texts]
        return waves, SR


class FakeListener:
    def __init__(self, speaker):
        self.speaker = speaker

    def transcribe(self, waves, sr):
        answers = []
        for text, seed in self.speaker.last_ones:
            wrong = "rotta" in text or ("capricciosa" in text and seed < 1000)
            answers.append("bla bla bla bla" if wrong else text)
        return answers


def test_generate_regenerates_discards_and_resumes(tmp_path):
    sentences = [
        {"id": "s00001", "origin": "cv", "text": "Una frase buona.", "spoken": "Una frase buona."},
        {"id": "s00002", "origin": "cv", "text": "Una frase capricciosa.", "spoken": "Una frase capricciosa."},
        {"id": "s00003", "origin": "book", "text": "Una frase rotta.", "spoken": "Una frase rotta."},
    ]
    write_sentences(sentences, tmp_path / "sentences.jsonl")
    speaker = FakeSpeaker()
    generate(tmp_path / "sentences.jsonl", tmp_path / "data", batch=8, attempts=2, speaker=speaker,
           listener=FakeListener(speaker))  # fmt: skip
    check_log = {r["id"]: r for r in read_jsonl(tmp_path / "data" / "raw" / "check_log.jsonl")}
    assert check_log["s00001"]["attempts"] == 1 and check_log["s00001"]["kept"]
    assert check_log["s00002"]["attempts"] == 2 and check_log["s00002"]["cer"] == 0 and check_log["s00002"]["kept"]
    assert check_log["s00003"]["attempts"] == 3 and not check_log["s00003"]["kept"]
    metadata = (tmp_path / "data" / "raw" / "metadata.csv").read_text(encoding="utf-8").splitlines()
    assert metadata == ["s00001|Una frase buona.", "s00002|Una frase capricciosa."]
    x, sr = audio.read_wav(tmp_path / "data" / "raw" / "wavs" / "s00002.wav")
    assert sr == SR and len(x) == SR // 2
    assert not (tmp_path / "data" / "raw" / "wavs" / "s00003.wav").exists()
    # resuming: nothing to redo, the speaker is not called again
    calls = len(speaker.calls)
    generate(tmp_path / "sentences.jsonl", tmp_path / "data", speaker=speaker, listener=FakeListener(speaker))
    assert len(speaker.calls) == calls
    # a new sentence in the file: only that one is generated
    write_sentences(sentences + [{"id": "s00004", "origin": "cv", "text": "Ancora una.", "spoken": "Ancora una."}],
                 tmp_path / "sentences.jsonl")  # fmt: skip
    generate(tmp_path / "sentences.jsonl", tmp_path / "data", speaker=speaker, listener=FakeListener(speaker))
    assert speaker.calls[-1][0] == ["Ancora una."]
    assert json.loads((tmp_path / "data" / "raw" / "check_log.jsonl").read_text().splitlines()[-1])["id"] == "s00004"


def test_template_sentences_are_modern_and_repeatable():
    a, b = template_sentences(50, seed=1), template_sentences(50, seed=1)
    assert a == b and len(a) == 50
    assert any(any(c.isdigit() for c in f) for f in a)


def test_common_voice_keeps_the_exam_sentences_out(tmp_path):
    originals = tmp_path / "common_voice_originals"
    originals.mkdir()
    (originals / "frasi.txt").write_text("Ci vediamo domani sera?\nOggi piove molto forte.\nOggi piove molto forte.\n")
    (originals / "sentence-collector.txt").write_text("Una frase <strana> con simboli.\nNo.\n")
    kept = common_voice_sentences(tmp_path)
    assert kept == ["Oggi piove molto forte."]  # exam sentences, duplicates and odd sentences stay out
    assert (tmp_path / "common_voice.txt").read_text().strip() == "Oggi piove molto forte."
