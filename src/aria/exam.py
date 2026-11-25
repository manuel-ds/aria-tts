"""The exam: a fixed, repeatable comparison between models.

Uses two sets of sentences:
  - test: the dataset's test clips, never seen in training, with the real audio to compare
    melody and speed against;
  - modern: 28 sentences of today (numbers, acronyms, English words, questions…),
    resources/exam_sentences.txt.

The steps can run on different machines:
    python -m aria.exam generate --model data/models/aria.pt --name aria
    python -m aria.exam judge --name aria [--whisper]
    python -m aria.exam summary v2_gan aria
    python -m aria.exam blind v2_gan aria          # blind listening test

Everything goes to data/exam/<name>/.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np

from aria import audio
from aria.dataset import edit_distance
from aria.letters import strip_accents
from aria.normalize import normalize_text
from aria.synth import SR

EXAM = Path("data/exam")
SENTENCES = Path(__file__).parent / "resources" / "exam_sentences.txt"


# ---------------------------------------------------------------------------------------
# The sentences
# ---------------------------------------------------------------------------------------


def modern_sentences() -> list[dict]:
    sentences, category = [], ""
    for row in SENTENCES.read_text(encoding="utf-8").splitlines():
        if row.startswith("##"):  # comment
            continue
        if row.startswith("# "):  # start of a category
            category = row[2:].strip()
        elif row.strip():
            sentences.append({"id": f"modern_{len(sentences) + 1:02d}", "text": row.strip(), "category": category})
    return sentences


def test_sentences(folder: Path = EXAM / "test") -> list[dict]:
    with open(folder / "manifest.jsonl", encoding="utf-8") as f:
        return [json.loads(r) for r in f]


def comparable(text: str) -> str:
    """The text stripped to the bone to compare transcriptions: lowercase words, no accents
    or punctuation, numbers in words. "Il 15 marzo!" → "il quindici marzo"."""
    text = strip_accents(normalize_text(text).lower()).replace("'", "").replace("’", "")
    return re.sub(r"[^a-z]+", " ", text).strip()  # the apostrophe joins: "dell'anno" → "dellanno"


def errors(heard: str, text: str) -> dict:
    """Letter error (CER, ignoring how words are split) and word error (WER)."""
    real, hypothesis = comparable(text), comparable(heard)
    return {
        "cer": edit_distance(hypothesis.replace(" ", ""), real.replace(" ", "")) / max(len(real.replace(" ", "")), 1),
        "wer": edit_distance(hypothesis.split(), real.split()) / max(len(real.split()), 1),
    }


# ---------------------------------------------------------------------------------------
# 1. Generate: the model reads all the sentences
# ---------------------------------------------------------------------------------------


def generate(model_path: Path, name: str, melody: str = "mean", temperature: float = 1.0) -> None:
    import torch

    from aria.train import load
    from aria.speak import model_phonemes

    model = load(model_path)
    output = EXAM / name
    measurements = {}
    for group, sentences in (("test", test_sentences()), ("modern", modern_sentences())):
        (output / group).mkdir(parents=True, exist_ok=True)
        for f in sentences:
            torch.manual_seed(0)  # the synthesizer's noise: always the same
            phonemes = f["phonemes"] if group == "test" else model_phonemes(f["text"])
            y = model.speak(phonemes, melody=melody, temperature=temperature).numpy()
            y = 0.9 * y / max(np.abs(y).max(), 1e-6)
            sr = model.c.sr
            audio.write_wav(output / group / f"{f['id']}.wav", y, sr)
            if group == "test":
                real, sr_true = audio.read_wav(EXAM / "test" / "clip" / f"{f['id']}.wav")
                c_real, c_fake = audio.voice_profile(real, sr_true, f["text"]), audio.voice_profile(y, sr, f["text"])
                measurements[f["id"]] = {
                    "pitch_range": c_fake["range_semitones"] / max(c_real["range_semitones"], 1e-6),
                    "speed": c_fake["syllables_per_second"] / c_real["syllables_per_second"],
                    "duration": (len(y) / sr) / (len(real) / sr_true),
                }
    (output / "model.txt").write_text(str(model_path))
    (output / "measurements.json").write_text(json.dumps(measurements))
    print(f"generated {len(measurements)} test sentences and {len(modern_sentences())} modern ones in {output}")


# ---------------------------------------------------------------------------------------
# 2. Judge: what does a speech recognizer understand?
# ---------------------------------------------------------------------------------------


def transcriber(which: str):
    """Returns an audio → text function. wav2vec2 (letters) or Whisper (words)."""
    import torch

    if which == "wav2vec2":
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

        from aria.dataset import ALIGNER_MODEL

        asr = Wav2Vec2ForCTC.from_pretrained(ALIGNER_MODEL).eval()
        tok = Wav2Vec2CTCTokenizer.from_pretrained(ALIGNER_MODEL)

        def transcribe(x):
            with torch.inference_mode():
                ids = asr(torch.tensor((x - x.mean()) / np.sqrt(x.var() + 1e-7))[None]).logits[0].argmax(-1)
            return tok.decode(ids)

        return transcribe

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    asr = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device).eval()

    def transcribe(x):
        inputs = processor(x, sampling_rate=SR, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = asr.generate(inputs, language="it", task="transcribe")
        return processor.batch_decode(ids, skip_special_tokens=True)[0]

    return transcribe


def judge(name: str, which: str = "wav2vec2") -> None:
    transcribe = transcriber(which)
    judgements = {}
    texts = {f["id"]: f for f in test_sentences()} | {f["id"]: f for f in modern_sentences()}
    for wav in sorted((EXAM / name).glob("*/*.wav")):
        x, sr = audio.read_wav(wav)
        heard = transcribe(audio.resample(x, sr, SR))  # speech recognizers listen at 16 kHz
        judgements[wav.stem] = {"heard": heard, **errors(heard, texts[wav.stem]["text"])}
    (EXAM / name / f"judgements_{which}.json").write_text(json.dumps(judgements, ensure_ascii=False, indent=1))
    print(f"{name}: judged {len(judgements)} sentences with {which}")


# ---------------------------------------------------------------------------------------
# 3. Summary
# ---------------------------------------------------------------------------------------


def summary(names: list[str]) -> None:
    modern = modern_sentences()
    categories = list(dict.fromkeys(f["category"] for f in modern))
    rows: list[tuple[str, list[str]]] = []
    for which in ("wav2vec2", "whisper"):
        for name in names:
            if not (EXAM / name / f"judgements_{which}.json").exists():
                break
        else:
            texts = {f["id"]: f["text"] for f in test_sentences() + modern}
            judgements = {n: {i: errors(g["heard"], texts[i]) for i, g in
                           json.loads((EXAM / n / f"judgements_{which}.json").read_text()).items()} for n in names}  # fmt: skip
            mean = lambda n, ids, k: 100 * np.mean([judgements[n][i][k] for i in ids])  # noqa: E731
            test_ids = [i for i in judgements[names[0]] if not i.startswith("modern")]
            rows.append((f"{which}: wrong letters, test", [f"{mean(n, test_ids, 'cer'):.1f}%" for n in names]))
            rows.append((f"{which}: wrong words, test", [f"{mean(n, test_ids, 'wer'):.1f}%" for n in names]))
            for cat in categories:
                ids = [f["id"] for f in modern if f["category"] == cat]
                rows.append((f"{which}: letters, {cat}", [f"{mean(n, ids, 'cer'):.0f}%" for n in names]))
    measurements = {n: json.loads((EXAM / n / "measurements.json").read_text()) for n in names}
    for key, label in (("pitch_range", "melody range (real = 100%)"),
                       ("speed", "reading speed (real = 100%)"),
                       ("duration", "sentence duration (real = 100%)")):  # fmt: skip
        rows.append((label, [f"{100 * np.median([m[key] for m in measurements[n].values()]):.0f}%" for n in names]))
    width = max(len(r[0]) for r in rows)
    print(" " * width + "".join(f"{n:>12}" for n in names))
    for label, values in rows:
        print(f"{label:<{width}}" + "".join(f"{v:>12}" for v in values))


# ---------------------------------------------------------------------------------------
# 4. Blind listening test
# ---------------------------------------------------------------------------------------


def blind(name_a: str, name_b: str, count: int = 12) -> None:
    """Pairs of the same sentence said by the two models, in random order: you pick the
    better one without knowing which is which. The key stays in key.json: don't open it first!"""
    folder = EXAM / f"blind_{name_a}_{name_b}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rng = random.Random(42)
    modern = [f for f in modern_sentences()]
    test = test_sentences()
    choices = rng.sample(modern, count // 2) + rng.sample(test, count - count // 2)
    rng.shuffle(choices)
    key, rows = {}, ["# Blind listening test", "",
                     "For each pair listen to A and B, then write which you prefer (A, B or =) and a score from 1 to 5 for each.", "",
                     "| # | sentence | files | preferred | score A | score B |", "|---|---|---|---|---|---|"]  # fmt: skip
    for i, f in enumerate(choices, 1):
        group = "modern" if f["id"].startswith("modern") else "test"
        order = [name_a, name_b]
        rng.shuffle(order)
        for letter, name in zip("AB", order):
            shutil.copy(EXAM / name / group / f"{f['id']}.wav", folder / f"{i:02d}_{letter}.wav")
        key[f"{i:02d}"] = {"A": order[0], "B": order[1], "id": f["id"]}
        rows.append(f"| {i} | {f['text'][:70]} | `{i:02d}_A.wav` / `{i:02d}_B.wav` | | | |")
    (folder / "questions.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (folder / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{count} pairs in {folder} — open questions.md (and not key.json!)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.exam", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--melody", choices=("mean", "painter"), default="mean")
    p.add_argument("--temperature", type=float, default=1.0, help="the painter's expressiveness")
    p = sub.add_parser("judge")
    p.add_argument("--name", required=True)
    p.add_argument("--whisper", action="store_true", help="use Whisper instead of wav2vec2")
    p = sub.add_parser("summary")
    p.add_argument("names", nargs="+")
    p = sub.add_parser("blind")
    p.add_argument("name_a")
    p.add_argument("name_b")
    p.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.model, args.name, args.melody, args.temperature)
    elif args.command == "judge":
        judge(args.name, "whisper" if args.whisper else "wav2vec2")
    elif args.command == "summary":
        summary(args.names)
    else:
        blind(args.name_a, args.name_b, args.count)


if __name__ == "__main__":
    main()
