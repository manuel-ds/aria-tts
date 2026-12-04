"""Make a trained model speak, and hear it right away. Without --model, Aria speaks.

    uv run python -m aria.speak                                  # interactive: type, press enter, listen
    uv run python -m aria.speak "Ci vediamo domani alle 8?"      # a single sentence
    uv run python -m aria.speak "Ciao!" -o ciao.wav              # save instead of playing
    uv run python -m aria.speak --demo                           # 6 ready-made sentences, picked at random
    uv run python -m aria.speak --demo 10                        # as many as you like

In interactive mode:
    :speed 0.8           slower (1 = normal, 1.3 = faster)
    :pitch 1.2           higher (0.8 = lower)
    :melody painter      the melody drawn by the painter (mean = the predicted one, the default)
    :expressiveness 1.5  how much the painter's melody moves
    :seed 3              another melody from the painter
    :jitter 0.1          small pitch irregularities, in semitones
    :tail 0.08           seconds over which the last sound fades out
    :emotion joy         with an emotional model: joy, sadness, anger, fear, calm, neutral,
                         three numbers (valence,arousal,dominance), or auto = read from the text
    :intensity 1.3       how strong the emotion is (0 = neutral, 1 = as learned)
    :save                turn saving to data/listening/speak/ on or off
    up arrow             recalls previous sentences
    empty line           quits
"""

from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from aria import audio
from aria.emotion import nearest, vector
from aria.emotion_text import default as text_emotion
from aria.normalize import normalize_text
from aria.train import load
from aria.phonemes import PUNCTUATION, transcribe_sentence
from aria.synth import SR

ROOT = Path(__file__).resolve().parents[2]  # the project folder: so it works from any folder
DEFAULT_MODEL = ROOT / "data/models/aria.safetensors"  # version 4: voice 7 at 24 kHz, with emotions
MODEL_REPO = "manueldona/aria-tts"  # where DEFAULT_MODEL is downloaded from the first time
SAVE_FOLDER = ROOT / "data/listening/speak"
TAIL = 0.08  # 80 ms: the "short" tail, chosen by ear (see Voice.speak)


def default_tail(model) -> float:
    """The tail is only for M-AILABS models (16 kHz), whose recordings had the end of the
    sentences cut off. Aria (24 kHz, synthetic voice) already ends by itself: the tail would
    repeat the last frame, which is almost all breath, and the ending would sound long and
    aspirated."""
    return TAIL if model.c.sr == 16000 else 0.0


DEMO_SENTENCES = Path(__file__).parent / "resources/demo_sentences.txt"


def default_model() -> Path:
    """Aria's weights: downloaded from Hugging Face the first time (about 23 MB), then reused."""
    if not DEFAULT_MODEL.exists():
        from huggingface_hub import hf_hub_download

        print(f"downloading Aria from huggingface.co/{MODEL_REPO} ...")
        for name in (DEFAULT_MODEL.name, DEFAULT_MODEL.with_suffix(".json").name):
            hf_hub_download(MODEL_REPO, name, local_dir=DEFAULT_MODEL.parent)
    return DEFAULT_MODEL


def demo_sentences(count: int | None = None, seed: int | None = None) -> list[str]:
    """Ready-made sentences to hear the model on the fly; with `count`, picked at random."""
    rows = DEMO_SENTENCES.read_text(encoding="utf-8").splitlines()
    sentences = [r.strip() for r in rows if r.strip() and not r.startswith("#")]
    if count is None:
        return sentences
    return random.Random(seed).sample(sentences, min(count, len(sentences)))


CLAUSE_BREAK = re.compile(
    r"\s+(?:quando|mentre|perché|poiché|finché|ma|eppure|però|quindi|allora|"
    r"e\s+(?:il|la|lo|i|gli|le|l'|un|uno|una|un'|in|non|poi|così|subito|ora|adesso|intanto))\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Splits normalized text into sentences at terminal punctuation so long paragraphs stay inside
    the model's training length and get a natural breath pause at every period."""
    parts = re.split(r"(?<=[.!?…])\s+", re.sub(r"\s+", " ", text).strip())
    kept = [p.strip() for p in parts if any(ch.isalnum() for ch in p)]
    return kept or ([text.strip()] if text.strip() else [])


def add_clause_breaths(sentence: str, min_words: int = 12) -> str:
    """In long comma-free clauses, inserts a light breath comma before natural Italian clause
    boundaries (e.g. 'vuota e il lampione' -> 'vuota, e il lampione')."""
    out = []
    for part in sentence.split(","):
        if len(part.strip().split()) >= min_words:
            mid = len(part) / 2
            best_pos, best_dist = -1, float("inf")
            for m in CLAUSE_BREAK.finditer(part):
                pos = m.start()
                if len(part[:pos].strip().split()) >= 4 and len(part[pos:].strip().split()) >= 4:
                    dist = abs(pos - mid)
                    if dist < best_dist:
                        best_dist, best_pos = dist, pos
            if best_pos >= 0:
                part = part[:best_pos] + "," + part[best_pos:]
        out.append(part)
    return ",".join(out)


def model_phonemes(text: str) -> list[str]:
    """As in the dataset: a "|" pause at the start, and at the end if there is no punctuation."""
    phonemes = [str(f) for f in transcribe_sentence(text)]
    return ["|"] + phonemes + ([] if phonemes and phonemes[-1] in PUNCTUATION else ["|"])


def player() -> list[str] | None:
    """The program that plays audio: afplay on macOS, paplay or aplay on Linux.
    Another one can be chosen with the ARIA_PLAYER environment variable."""
    if os.environ.get("ARIA_PLAYER"):
        return os.environ["ARIA_PLAYER"].split()
    for command in (["afplay"], ["paplay"], ["aplay", "-q"]):
        if shutil.which(command[0]):
            return command
    return None


def play(y: np.ndarray, sr: int = SR) -> None:
    """Writes the audio to a temporary file, plays it and deletes it."""
    command = player()
    if command is None:
        print("   (no program to play audio: use -o to save it)")
        return
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = Path(f.name)
    try:
        audio.write_wav(path, y, sr)
        subprocess.run([*command, str(path)], check=False)
    finally:
        path.unlink(missing_ok=True)


def read_aloud(model, text: str, speed: float = 1.0, pitch: float = 1.0, melody: str = "mean",
               expressiveness: float = 1.0, seed: int = 0, jitter: float = 0.0, tail: float = 0.0,
               emotion: str = "auto", intensity: float = 1.0):
    """Reads a text aloud exactly as `python -m aria.speak` does: normalization, one sentence at a
    time with a short pause between them, the emotion of each sentence read from its words
    ("auto", for the 4-emotion models) or the one given, and the loudness that keeps anger louder
    than sadness. Returns (wave, the emotions read, the last sentence's phonemes and emotion)."""
    chunks = split_sentences(normalize_text(text))
    auto = emotion == "auto"
    chosen = None if auto else vector(emotion)
    # "auto": the emotion of each sentence read from its words (aria.emotion_text), for the
    # 4-emotion models; older models read it with their own head (emotion=None)
    by_words = auto and model.c.emotion == 4
    last_emotion = chosen
    gap = np.zeros(int(round(0.38 / speed * model.c.sr)), dtype=np.float32)
    parts, last_phonemes, read = [], [], []
    for idx, ch in enumerate(chunks):
        phonemes = model_phonemes(add_clause_breaths(ch))
        last_phonemes = phonemes
        if by_words:
            last_emotion = text_emotion().vector(ch)
            read.append(nearest(last_emotion))
        piece = model.speak(phonemes, speed=speed, pitch=pitch, melody=melody, temperature=expressiveness,
                            seed=seed + idx, jitter=jitter, tail=tail, emotion=last_emotion,
                            intensity=intensity).numpy()  # fmt: skip
        parts.append(piece)
        if idx + 1 < len(chunks):
            parts.append(gap)
    y = np.concatenate(parts) if len(parts) > 1 else parts[0]
    if getattr(model.c, "emotion_film", False):
        # preserve relative loudness across emotions (anger louder, sadness softer) with safety limiter
        y = y * min(1.85, 0.92 / max(float(np.abs(y).max()), 1e-6))
    else:
        y = 0.9 * y / max(np.abs(y).max(), 1e-6)
    return y, read, last_phonemes, last_emotion


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.speak", description="Make the model speak.")
    parser.add_argument("text", nargs="*")
    parser.add_argument("--demo", type=int, nargs="?", const=6, metavar="N",
                        help="play N ready-made sentences, picked at random (6 if you don't say)")
    parser.add_argument("--model", type=Path, help="a saved model (default: Aria, downloaded the first time)")
    parser.add_argument("-o", "--output", type=Path, help="save to this wav file instead of playing")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch", type=float, default=1.0)
    parser.add_argument("--melody", choices=("mean", "painter"), default="mean",
                        help="the predicted melody (mean) or the one drawn by the painter")
    parser.add_argument("--expressiveness", type=float, default=1.0, help="the painter's temperature: higher, wider")
    parser.add_argument("--jitter", type=float, default=0.0, help="small pitch irregularities, in semitones")
    parser.add_argument("--tail", type=float, default=None,
                        help="seconds over which the last sound fades out instead of stopping "
                             "(0 = as the model does; default: 0.08 for 16 kHz models, 0 for Aria)")
    parser.add_argument("--emotion", default="auto",
                        help="with an emotional model: joy, anger, sadness, fear, neutral (or Italian names), "
                             "a blend like \"paura:0.7,tristezza:0.4\", or auto (default) = read from the text")
    parser.add_argument("--intensity", type=float, default=1.0,
                        help="emotion strength / CFG scale (0 = neutral, 1 = normal, 1.5 = stronger)")
    args = parser.parse_args()

    args.model = args.model or default_model()
    model = load(args.model)
    settings = {"speed": args.speed, "pitch": args.pitch, "save": False, "melody": args.melody,
                "expressiveness": args.expressiveness, "seed": 0, "jitter": args.jitter,
                "tail": default_tail(model) if args.tail is None else args.tail,
                "emotion": args.emotion, "intensity": args.intensity}  # fmt: skip
    if args.emotion != "auto" and not model.c.emotion:
        raise SystemExit(f"{args.model} was trained without emotions: drop --emotion")

    def say(text: str, output: Path | None = None) -> None:
        start = time.time()
        y, read, last_phonemes, last_emotion = read_aloud(model, text, **{k: v for k, v in settings.items() if k != "save"})
        auto = settings["emotion"] == "auto"
        heard = ""
        if len(read) > 1:
            heard = f" · emotions read in the words, sentence by sentence: {' → '.join(read)}"
        elif model.c.emotion:
            e = model.emotion_of(last_phonemes) if last_emotion is None else last_emotion
            how = "read in the text" if auto else "chosen"
            heard = f" · emotion {how}: {nearest(e)} ({', '.join(f'{v:+.2f}' for v in e)})"
        print(f"   {len(y) / model.c.sr:.1f} s of audio in {(time.time() - start) * 1000:.0f} ms{heard}")
        if settings["save"] and output is None:
            SAVE_FOLDER.mkdir(parents=True, exist_ok=True)
            output = SAVE_FOLDER / f"{len(list(SAVE_FOLDER.glob('*.wav'))) + 1:03d}.wav"
        if output:
            audio.write_wav(output, y, model.c.sr)
            print(f"   saved to {output}")
        if not args.output:
            play(y, model.c.sr)

    if args.text:
        say(" ".join(args.text), args.output)
        return

    if args.demo:
        try:
            for sentence in demo_sentences(args.demo):
                print(f"\n{sentence}")
                say(sentence)
        except KeyboardInterrupt:  # Ctrl+C: that's enough
            print()
        return

    try:
        import readline  # noqa: F401  (enables the up arrow to recall sentences)
    except ImportError:
        pass
    print(f"Model: {args.model}")
    print("Type a sentence and press enter to hear it. Commands: :speed N · :pitch N · :melody mean|painter · "
          ":expressiveness N · :seed N · :jitter N · :tail N · :emotion NAME|auto · :intensity N · :save · "
          "empty line to quit")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        if text.startswith(":"):
            name, _, value = text[1:].partition(" ")
            if name == "save":
                settings["save"] = not settings["save"]
                print(f"   saving {'on' if settings['save'] else 'off'}")
            elif name == "emotion" and value:
                if not model.c.emotion:
                    print("   this model was trained without emotions")
                    continue
                try:
                    settings["emotion"] = "auto" if value == "auto" else ",".join(map(str, vector(value)))
                    print(f"   emotion = {value}")
                except ValueError as e:
                    print(f"   {e}")
            elif name in ("speed", "pitch", "expressiveness", "jitter", "tail", "intensity") and value:
                settings[name] = float(value)
                print(f"   {name} = {settings[name]}")
            elif name == "seed" and value:
                settings["seed"] = int(value)
                print(f"   seed = {settings['seed']} (with the painter: another reading of the same sentence)")
            elif name == "melody" and value in ("mean", "painter"):
                if value == "painter" and model.painter is None:
                    print("   this model has no melody painter")
                else:
                    settings["melody"] = value
                    print(f"   melody = {value}")
            else:
                print("   commands: :speed N · :pitch N · :melody mean|painter · :expressiveness N · :seed N · "
                      ":jitter N · :tail N · :emotion NAME|auto · :intensity N · :save")
            continue
        try:
            say(text)
        except KeyboardInterrupt:  # Ctrl+C stops the playback, not the program
            print()


if __name__ == "__main__":
    main()
