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
    :save                turn saving to data/listening/speak/ on or off
    up arrow             recalls previous sentences
    empty line           quits
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from aria import audio
from aria.train import load
from aria.phonemes import PUNCTUATION, transcribe_sentence
from aria.synth import SR

ROOT = Path(__file__).resolve().parents[2]  # the project folder: so it works from any folder
DEFAULT_MODEL = ROOT / "data/models/aria.safetensors"  # version 3: synthetic voice at 24 kHz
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
    args = parser.parse_args()

    args.model = args.model or default_model()
    model = load(args.model)
    settings = {"speed": args.speed, "pitch": args.pitch, "save": False, "melody": args.melody,
                "expressiveness": args.expressiveness, "seed": 0, "jitter": args.jitter,
                "tail": default_tail(model) if args.tail is None else args.tail}  # fmt: skip

    def say(text: str, output: Path | None = None) -> None:
        start = time.time()
        y = model.speak(model_phonemes(text), speed=settings["speed"],
                        pitch=settings["pitch"], melody=settings["melody"],
                        temperature=settings["expressiveness"], seed=settings["seed"],
                        jitter=settings["jitter"], tail=settings["tail"]).numpy()  # fmt: skip
        y = 0.9 * y / max(np.abs(y).max(), 1e-6)
        print(f"   {len(y) / model.c.sr:.1f} s of audio in {(time.time() - start) * 1000:.0f} ms")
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
          ":expressiveness N · :seed N · :jitter N · :tail N · :save · empty line to quit")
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
            elif name in ("speed", "pitch", "expressiveness", "jitter", "tail") and value:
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
                      ":jitter N · :tail N · :save")
            continue
        try:
            say(text)
        except KeyboardInterrupt:  # Ctrl+C stops the playback, not the program
            print()


if __name__ == "__main__":
    main()
