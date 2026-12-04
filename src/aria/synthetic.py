"""The synthetic dataset (version 3): Qwen3-TTS's "voice 6" reads sentences we choose.

    uv run --group data python -m aria.synthetic common-voice          # the Common Voice sentences
    uv run --group data python -m aria.synthetic sentences             # on the Mac: picks the sentences
    uv run --group data python -m aria.synthetic long                  # on the Mac: long passages (v4)
    python -m aria.synthetic generate --sentences S.jsonl --folder DATA  # on the GPU pod
    python -m aria.dataset all --folder DATA --source synthetic        # then the same as M-AILABS

Why: the M-AILABS recordings are 16 kHz, with room echo and sentence endings cut off, and they
only read 19th-century novels. A clean 24 kHz synthetic voice reading sentences we choose
raises the "ceiling" of what our model can learn (as tiny-voca does). The voice was chosen
by ear among 18 designed voices; its fingerprint is in data/qwen_voice/.

`generate` writes files in the same layout as the raw M-AILABS data (raw/wavs/<id>.wav and
raw/metadata.csv with "id|text"), so trimming, alignment and measurements stay those of
aria.dataset. Whisper listens to every sentence right away: if it gets too many letters
wrong, the sentence is regenerated with another seed and the best version is kept. It can be
interrupted and resumed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from pathlib import Path

FOLDER = Path("data/synthetic")
VOICE_DIR = Path("data/qwen_voice")  # the voices' fingerprints: <name>.json + <name>_reference.flac
VOICE_NAME = "voice6"  # Aria v3 learned from voice 6; v4 from voice 7 (--voice-name voice7)
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"  # Apache-2.0
SR = 24000
THRESHOLD = 0.05  # above this fraction of wrong letters (for Whisper) the sentence is regenerated
DISCARD = 0.15  # above this, even after the retries, the sentence stays out of the dataset
CHAR_BUDGET = 1800  # letters per batch: 16 sentences of 110 letters, fewer when they are long (24 GB)
COMMON_VOICE = "https://raw.githubusercontent.com/common-voice/common-voice/main/server/data/it/"
CV_SOURCES = ("frasi.txt", "sentence-collector.txt")  # written and donated by volunteers: CC0
ALLOWED = re.compile(r"^[a-zA-ZàèéìíòóùúÀÈÉÌÍÒÓÙÚ0-9 ,.;:!?'’\"«»\-–—…()%/€$]+$")


# ---------------------------------------------------------------------------------------
# 1. The sentences (on the Mac)
# ---------------------------------------------------------------------------------------


def read_sentences(path: Path) -> list[str]:
    return [r for r in path.read_text(encoding="utf-8").splitlines() if r.strip()]


def pronounceable(text: str) -> bool:
    """Can our phonemizer read the sentence without errors?"""
    from aria.dataset import sequence
    from aria.phonemes import transcribe_sentence
    from aria.model import encode

    try:
        encode([str(f) for f in transcribe_sentence(text)])
        return bool(sequence(text)[1])
    except (KeyError, AssertionError, ValueError):
        return False


def common_voice_sentences(folder: Path = FOLDER) -> list[str]:
    """The Common Voice (CC0) sentences, cleaned: plain form, 3 to 20 words, no duplicates,
    no exam sentences, readable by our phonemizer. Saved in folder/common_voice.txt."""
    from aria.exam import comparable, modern_sentences, test_sentences

    originals = folder / "common_voice_originals"
    originals.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in CV_SOURCES:
        if not (originals / name).exists():
            subprocess.run(["curl", "-sL", COMMON_VOICE + name, "-o", str(originals / name)], check=True)
        rows += [r.strip().replace("’", "'") for r in (originals / name).read_text(encoding="utf-8").splitlines()]
    exam = {comparable(f["text"]) for f in modern_sentences() + test_sentences()}
    kept, seen = [], set()
    for sentence in rows:
        if not sentence or not ALLOWED.match(sentence) or not 3 <= len(sentence.split()) <= 20:
            continue
        key = comparable(sentence)
        if key in seen or key in exam or not pronounceable(sentence):
            continue
        seen.add(key)
        kept.append(sentence)
    (folder / "common_voice.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"{len(kept)} sentences in {folder / 'common_voice.txt'}")
    return kept


def template_sentences(count: int = 400, seed: int = 0) -> list[str]:
    """Modern sentences built from templates: numbers, times, dates, prices, foreign words."""
    from aria.normalize import FOREIGN_WORDS

    rng = random.Random(seed)
    cities = ["Roma", "Milano", "Napoli", "Torino", "Firenze", "Bologna", "Venezia", "Palermo", "Genova", "Bari"]
    things = ["il biglietto", "la spesa", "il caffè", "la pizza", "il taxi", "la bolletta", "il libro", "le scarpe"]
    days = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
    months = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
              "ottobre", "novembre", "dicembre"]  # fmt: skip
    foreign_list = sorted(k for k in FOREIGN_WORDS if " " not in k and "-" not in k and len(k) > 3)

    def clock():
        return f"{rng.randint(6, 22)}:{rng.choice(['00', '05', '15', '20', '30', '40', '45', '50'])}"

    def price():
        return f"{rng.randint(1, 250)},{rng.choice(['00', '10', '50', '90', '99'])} euro"

    def foreign():
        return rng.choice(foreign_list)

    templates = [
        lambda: f"Il treno per {rng.choice(cities)} parte alle {clock()}.",
        lambda: f"Ho pagato {rng.choice(things)} {price()}.",
        lambda: f"La riunione è {rng.choice(days)} alle {clock()}.",
        lambda: f"Ci vediamo il {rng.randint(2, 28)} {rng.choice(months)} a {rng.choice(cities)}.",
        lambda: f"Sono nato il {rng.randint(1, 28)}/{rng.randint(1, 12)}/{rng.randint(1950, 2015)}.",
        lambda: f"Il negozio chiude alle {clock()}, sbrigati!",
        lambda: f"Abbiamo venduto il {rng.randint(5, 95)}% dei biglietti.",
        lambda: f"Abito in via Garibaldi {rng.randint(1, 180)}, al {rng.randint(1, 9)}° piano.",
        lambda: f"Mi mandi il {foreign()} entro {rng.choice(days)}?",
        lambda: f"Oggi ho parlato del {foreign()} con il {foreign()}.",
        lambda: f"Senza il {foreign()} non riesco a lavorare.",
        lambda: f"Il {foreign()} costa {price()}, è troppo?",
        lambda: f"A {rng.choice(cities)} ci sono {rng.randint(2, 40)} gradi.",
        lambda: f"Ho fatto {rng.randint(2, 30)} chilometri in {rng.randint(10, 59)} minuti.",
        lambda: f"Il volo per {rng.choice(cities)} è stato cancellato alle {clock()}.",
        lambda: f"Nel {rng.randint(1900, 2030)} la città aveva {rng.randint(2, 900)}.{rng.randint(100, 999)} abitanti.",
        lambda: f"Ti richiamo tra {rng.randint(2, 50)} minuti, va bene?",
        lambda: f"Ho comprato {rng.randint(2, 12)} {rng.choice(['mele', 'uova', 'bottiglie', 'quaderni'])} per {price()}.",
    ]
    sentences = set()
    while len(sentences) < count:
        sentences.add(rng.choice(templates)())
    return sorted(f for f in sentences if f)


def _words(text: str) -> int:
    return len(text.split())


def choose_sentences(
    n_cv: int = 12500, n_books: int = 3500, n_templates: int = 800, seed: int = 0
) -> list[dict]:
    """The dataset's sentences, from three cleanly licensed sources, with no duplicates and no
    exam sentences.

    - Common Voice (CC0): the cleaned sentences from `common_voice_sentences`
      (FOLDER/common_voice.txt);
    - the M-AILABS novels (public domain): good sentences, neither too short nor too long;
    - sentences built from templates: numbers, dates, times, prices, foreign words.
    """
    from aria.exam import comparable, modern_sentences, test_sentences
    from aria.normalize import normalize_text

    rng = random.Random(seed)
    exam = {comparable(f["text"]) for f in modern_sentences() + test_sentences()}
    cv = read_sentences(FOLDER / "common_voice.txt")
    books = []
    with open(FOLDER / "mailabs" / "manifest.jsonl", encoding="utf-8") as f:
        for row in f:
            r = json.loads(row)
            if "discarded" in r or r.get("cer", 1) > 0.05 or not 4 <= _words(r["text"]) <= 22:
                continue
            books.append(r["text"].replace("’", "'").strip())
    templates = template_sentences(n_templates * 3, seed=seed + 1)

    choices, seen = [], set(exam)
    for origin, source_name, count in (("cv", cv, n_cv), ("book", books, n_books), ("template", templates, n_templates)):
        candidates = source_name[:]
        rng.shuffle(candidates)
        taken = 0
        for text in candidates:
            key = comparable(text)
            if taken >= count or not key or key in seen or not pronounceable(text):
                continue
            seen.add(key)
            choices.append({"origin": origin, "text": text, "spoken": normalize_text(text)})
            taken += 1
    rng.shuffle(choices)
    for i, f in enumerate(choices, 1):
        f["id"] = f"s{i:05d}"
    return choices


def long_passages(count: int = 1200, min_words: int = 25, max_words: int = 45, seed: int = 0) -> list[dict]:
    """Long passages (25–45 words) for Aria v4: v3 never heard a sentence over 22 words, so it
    never learned how a long sentence breathes and falls at the end.

    They come from the M-AILABS novels (public domain): consecutive clips of the same chapter
    joined together, starting where a sentence starts and ending where one ends. Only clips that
    Whisper read back almost perfectly (text matching the book), never an exam sentence."""
    from aria.exam import comparable, modern_sentences, test_sentences
    from aria.normalize import normalize_text

    exam = [comparable(f["text"]) for f in modern_sentences() + test_sentences()]
    clips: dict[str, list[tuple[int, str | None]]] = {}
    with open(FOLDER / "mailabs" / "manifest.jsonl", encoding="utf-8") as f:
        for row in f:
            r = json.loads(row)
            chapter, _, number = r["id"].rpartition("_f")
            good = "discarded" not in r and r.get("cer", 1) <= 0.05 and ALLOWED.match(r["text"])
            text = r["text"].replace("’", "'").strip() if good else None
            clips.setdefault(chapter, []).append((int(number), text))
    candidates = []
    for chapter, rows in clips.items():
        rows.sort()
        for i, (number, text) in enumerate(rows):
            previous = rows[i - 1][1] if i and rows[i - 1][0] == number - 1 else None
            if not text or not text[0].isupper() or not (previous or "").endswith((".", "!", "?", "…")):
                continue  # a passage starts where a sentence starts
            words, pieces, j = 0, [], i
            while j < len(rows) and rows[j][1] and rows[j][0] == number + (j - i) and words < max_words:
                pieces.append(rows[j][1])
                words += _words(rows[j][1])
                if min_words <= words <= max_words and rows[j][1].endswith((".", "!", "?", "…")):
                    candidates.append((chapter, [r[0] for r in rows[i : j + 1]], " ".join(pieces)))
                    break
                j += 1
    rng = random.Random(seed)
    rng.shuffle(candidates)
    used: set[tuple[str, int]] = set()
    chosen = []
    for chapter, numbers, text in candidates:
        if len(chosen) >= count or any((chapter, n) in used for n in numbers):
            continue
        key = comparable(text)
        if any(e and e in key for e in exam) or not pronounceable(text):
            continue
        used.update((chapter, n) for n in numbers)
        chosen.append({"origin": "long", "text": text, "spoken": normalize_text(text)})
    for i, f in enumerate(chosen, 1):
        f["id"] = f"l{i:05d}"
    return chosen


def write_sentences(sentences: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in sentences:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(r) for r in f if r.strip()]


# ---------------------------------------------------------------------------------------
# 2. Generation (on the pod)
# ---------------------------------------------------------------------------------------


def letter_error(text: str, spoken: str, heard: str) -> float:
    """How many letters Whisper got wrong, against the written or the normalized text
    (Whisper writes numbers sometimes in digits, sometimes in words): the better of the two."""
    from aria.dataset import edit_distance
    from aria.exam import comparable

    s = comparable(heard)
    return min(edit_distance(comparable(r), s) / max(len(comparable(r)), 1) for r in (text, spoken))


class Listener:
    """Whisper-small: transcribes many clips at once (at 16 kHz)."""

    def __init__(self, device: str = "cuda"):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.processor = WhisperProcessor.from_pretrained("openai/whisper-small")
        self.asr = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device).eval()

    def transcribe(self, waves: list, sr: int) -> list[str]:
        import torch

        from aria import audio

        to_16k = [audio.resample(w, sr, 16000) for w in waves]
        inputs = self.processor(to_16k, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = self.asr.generate(inputs.to(self.device), language="it", task="transcribe")
        return self.processor.batch_decode(ids, skip_special_tokens=True)


class Voice6:
    """A cloned voice (voice 6 or 7): Qwen3-TTS's Base model cloning the reference in data/qwen_voice."""

    def __init__(self, voice: Path = VOICE_DIR, name: str = VOICE_NAME):
        import numpy as np
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel

        fingerprint = json.loads((voice / f"{name}.json").read_text(encoding="utf-8"))
        ref, sr_ref = sf.read(voice / f"{name}_reference.flac")
        self.torch = torch
        self.model = Qwen3TTSModel.from_pretrained(BASE_MODEL, device_map="cuda:0", dtype=torch.bfloat16)
        self.prompt = self.model.create_voice_clone_prompt(ref_audio=(ref.astype(np.float32), sr_ref),
                                                           ref_text=fingerprint["reference_text"])  # fmt: skip

    def __call__(self, texts: list[str], seed: int = 0):
        self.torch.manual_seed(seed)
        return self.model.generate_voice_clone(text=texts, language=["Italian"] * len(texts),
                                               voice_clone_prompt=self.prompt)  # fmt: skip


class EmotionalVoice6(Voice6):
    """Voice 6 with an emotion: Base clones one of the emotional references in
    data/qwen_voice/emotions (references.json says which emotion and how it was made).

    Two kinds of reference, both chosen by ear in blind tests (aria.emotion):
      - "takes": voice 6 itself reading an emotional text, the most expressive of many takes;
      - "identity_swap": a VoiceDesign voice with the emotion, but with voice 6's speaker
        vector (its "identity card") in place of its own, so the timbre stays voice 6's."""

    def __init__(self, voice: Path = VOICE_DIR, name: str = VOICE_NAME):
        import numpy as np
        import soundfile as sf

        super().__init__(voice, name)
        self.prompts = {}
        for r in json.loads((voice / "emotions" / "references.json").read_text(encoding="utf-8")):
            x, sr = sf.read(voice / "emotions" / f"{r['name']}.flac")
            prompt = self.model.create_voice_clone_prompt(ref_audio=(x.astype(np.float32), sr), ref_text=r["text"])
            if r["method"] == "identity_swap":
                prompt[0].ref_spk_embedding = self.prompt[0].ref_spk_embedding.clone()
            self.prompts[r["name"]] = prompt

    def __call__(self, texts: list[str], seed: int = 0, reference: str | None = None):
        if reference is None:
            return super().__call__(texts, seed)
        self.torch.manual_seed(seed)
        return self.model.generate_voice_clone(text=texts, language=["Italian"] * len(texts),
                                               voice_clone_prompt=self.prompts[reference])  # fmt: skip


def say_in_halves(say, texts: list[str], seed: int):
    """`say(texts, seed=…)`, but a batch that runs out of GPU memory is split in two and each half is
    said on its own (and so on): long sentences, or one that never ends, fill the memory of the
    whole batch. v4 stopped at sentence 10,000 of 16,800 for this."""
    try:
        return say(texts, seed=seed)
    except Exception as error:  # torch.OutOfMemoryError, without importing torch here
        if "out of memory" not in str(error).lower() or len(texts) == 1:
            raise
    # outside the except block, so the failed batch's tensors (kept alive by the traceback) are freed
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass
    half = len(texts) // 2
    print(f"   out of GPU memory with {len(texts)} sentences: two batches of {half} and {len(texts) - half}", flush=True)
    first, sr = say_in_halves(say, texts[:half], seed)
    second, _ = say_in_halves(say, texts[half:], seed + half)
    return list(first) + list(second), sr


def generate(
    sentences_path: Path, folder: Path, voice: Path = VOICE_DIR, batch: int = 16, threshold: float = THRESHOLD,
    attempts: int = 2, limit: int | None = None, speaker=None, listener=None, voice_name: str = VOICE_NAME,
    char_budget: int = CHAR_BUDGET,
) -> None:  # fmt: skip
    """Generates the audio of every missing sentence. For each batch: voice 6 says them, Whisper
    listens, those above `threshold` are regenerated (up to `attempts` times) and the best is
    kept. `speaker(texts, seed) → (waves, sr)` and `listener.transcribe(waves, sr)`: normally
    Qwen3-TTS and Whisper; the tests pass fake ones.

    Sentences with a "reference" (the emotional ones, from aria.emotion) are said by
    EmotionalVoice6 with that reference: a batch never mixes references."""
    import numpy as np

    from aria import audio

    raw = folder / "raw"
    (raw / "wavs").mkdir(parents=True, exist_ok=True)
    check_log = raw / "check_log.jsonl"
    done = {r["id"] for r in read_jsonl(check_log)}
    sentences = [f for f in read_jsonl(sentences_path) if f["id"] not in done]
    sentences = sentences[:limit] if limit else sentences
    print(f"sentences to generate: {len(sentences)} (already done: {len(done)})", flush=True)
    if not sentences:
        return
    # batches of equally long sentences (less waiting), one reference per batch; sorted by length,
    # so the sentence being added is the longest: long ones go in smaller batches (GPU memory)
    sentences.sort(key=lambda f: (f.get("reference") or "", len(f["spoken"])))
    groups = []
    for f in sentences:
        fits = (len(groups[-1]) + 1) * len(f["spoken"]) <= char_budget if groups else False
        if groups and len(groups[-1]) < batch and fits and groups[-1][0].get("reference") == f.get("reference"):
            groups[-1].append(f)
        else:
            groups.append([f])

    emotional = any(f.get("reference") for f in sentences)
    speaker = speaker or (EmotionalVoice6(voice, voice_name) if emotional else Voice6(voice, voice_name))
    listener = listener or Listener()

    start, seconds, regenerated, done_now = time.time(), 0.0, 0, 0
    for number, group in enumerate(groups):
        reference = group[0].get("reference")
        say = (lambda texts, seed: speaker(texts, seed=seed, reference=reference)) if reference else speaker
        best_ones: dict[str, dict] = {}
        finished: dict[str, int] = {}  # how many times we generated each sentence
        for attempt in range(1 + attempts):
            remaining = [f for f in group if f["id"] not in best_ones or best_ones[f["id"]]["cer"] > threshold]
            if not remaining:
                break
            regenerated += len(remaining) if attempt else 0
            waves, sr = say_in_halves(say, [f["spoken"] for f in remaining], seed=1000 * attempt + number * batch)
            assert sr == SR, f"the voice returned {sr} Hz"
            for f, w, heard in zip(remaining, waves, listener.transcribe(waves, sr)):
                finished[f["id"]] = attempt + 1
                cer = letter_error(f["text"], f["spoken"], heard)
                if f["id"] not in best_ones or cer < best_ones[f["id"]]["cer"]:
                    best_ones[f["id"]] = {"wave": np.asarray(w, dtype=np.float32), "cer": cer, "heard": heard.strip(),
                                          "choice": attempt + 1}  # fmt: skip
        with open(check_log, "a", encoding="utf-8") as fc, open(raw / "metadata.csv", "a", encoding="utf-8") as fm:
            for f in group:
                m = best_ones[f["id"]]
                good = m["cer"] <= DISCARD
                if good:
                    audio.write_wav(raw / "wavs" / f"{f['id']}.wav", m["wave"], SR)
                    fm.write(f"{f['id']}|{f['text']}\n")
                    seconds += len(m["wave"]) / SR
                emotion = {k: f[k] for k in ("emotion", "reference") if k in f}
                fc.write(json.dumps({"id": f["id"], "origin": f["origin"], "cer": round(m["cer"], 4), "heard": m["heard"],
                                     "attempts": finished[f["id"]], "choice": m["choice"], "kept": good} | emotion,
                                    ensure_ascii=False) + "\n")  # fmt: skip
        done_now += len(group)
        if number % 25 == 24 or done_now == len(sentences):
            elapsed = time.time() - start
            print(f"   {done_now}/{len(sentences)} sentences · {seconds / 3600:.2f} hours of audio · {elapsed / 60:.0f} min "
                  f"({seconds / elapsed:.1f}× real time) · regenerated {regenerated}", flush=True)  # fmt: skip
    summary(folder)


def summary(folder: Path) -> None:
    rows = read_jsonl(folder / "raw" / "check_log.jsonl")
    if not rows:
        return
    kept = [r for r in rows if r["kept"]]
    by_origin: dict[str, list[float]] = {}
    for r in kept:
        by_origin.setdefault(r["origin"], []).append(r["cer"])
    print(f"checked {len(rows)} sentences: kept {len(kept)}, discarded {len(rows) - len(kept)}; "
          f"regenerated at least once {sum(r['attempts'] > 1 for r in rows)}")  # fmt: skip
    for origin, v in sorted(by_origin.items()):
        print(f"   {origin:8s} {len(v):6d} sentences, mean wrong letters {100 * sum(v) / len(v):.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.synthetic", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("common-voice", help="download and clean the Common Voice sentences (CC0)")
    p = sub.add_parser("sentences", help="pick and normalize the sentences (on the Mac)")
    p.add_argument("--output", type=Path, default=FOLDER / "sentences.jsonl")
    p.add_argument("--cv", type=int, default=12500)
    p.add_argument("--books", type=int, default=3500)
    p.add_argument("--templates", type=int, default=800)
    p = sub.add_parser("long", help="long passages from the novels, 25–45 words (on the Mac)")
    p.add_argument("--output", type=Path, default=FOLDER / "long_sentences.jsonl")
    p.add_argument("--count", type=int, default=1200)
    p = sub.add_parser("generate", help="generate the audio with a cloned voice (on the GPU pod)")
    p.add_argument("--sentences", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--voice", type=Path, default=VOICE_DIR)
    p.add_argument("--voice-name", default=VOICE_NAME, help="voice6 (Aria v3) or voice7 (Aria v4)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--limit", type=int, help="only the first N sentences (for trials)")
    p = sub.add_parser("summary")
    p.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "common-voice":
        common_voice_sentences()
    elif args.command == "sentences":
        sentences = choose_sentences(args.cv, args.books, args.templates)
        write_sentences(sentences, args.output)
        counts: dict[str, int] = {}
        for f in sentences:
            counts[f["origin"]] = counts.get(f["origin"], 0) + 1
        print(f"{len(sentences)} sentences in {args.output}: {counts}")
        for f in random.Random(1).sample(sentences, 6):
            print(f"   [{f['origin']}] {f['text']}\n            → {f['spoken']}")
    elif args.command == "long":
        passages = long_passages(args.count)
        write_sentences(passages, args.output)
        words = sorted(_words(f["text"]) for f in passages)
        print(f"{len(passages)} passages in {args.output}: {words[0]}–{words[-1]} words, median {words[len(words) // 2]}")
        for f in random.Random(1).sample(passages, 3):
            print(f"   {f['text']}")
    elif args.command == "generate":
        generate(args.sentences, args.folder, args.voice, args.batch, attempts=args.attempts, limit=args.limit,
                 voice_name=args.voice_name)  # fmt: skip
    else:
        summary(args.folder)


if __name__ == "__main__":
    main()
