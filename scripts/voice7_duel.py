"""Duel of two voice-7 candidates (J = en_native_7, E = en_native_4) on new sentences.

    python scripts/voice7_duel.py --out OUT --sentences duel_sentences.json --voices en_native_7 en_native_4

OUT holds voices.json and refs/ from the pilot (scripts/voice7_pilot.py). Every voice reads
every sentence (the normalized "spoken" text, as the dataset would); Whisper large-v3 checks
the words and how Italian it sounds, as in the pilot.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
from voice7_pilot import BASE_MODEL, Listener, errors, mono  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sentences", type=Path, required=True)
    parser.add_argument("--voices", nargs="+", required=True)
    args = parser.parse_args()
    from qwen_tts import Qwen3TTSModel

    info = json.loads((args.out / "voices.json").read_text())
    sentences = json.loads(args.sentences.read_text())
    model = Qwen3TTSModel.from_pretrained(BASE_MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    for voice in args.voices:
        v = info[voice]
        ref, sr = sf.read(args.out / v["reference"])
        prompt = model.create_voice_clone_prompt(ref_audio=(mono(ref), sr), ref_text=v["reference_text"])
        torch.manual_seed(1)
        texts = [s["spoken"] for s in sentences]
        waves, sr = model.generate_voice_clone(text=texts, language=["Italian"] * len(texts), voice_clone_prompt=prompt)
        folder = args.out / "duel" / voice
        folder.mkdir(parents=True, exist_ok=True)
        for s, w in zip(sentences, waves):
            sf.write(folder / f"{s['id']}.flac", mono(w), sr)
        print(f"duel: {voice} done", flush=True)
    del model
    torch.cuda.empty_cache()
    listener = Listener()
    with open(args.out / "duel" / "scores.jsonl", "w", encoding="utf-8") as f:
        for voice in args.voices:
            waves = [sf.read(args.out / "duel" / voice / f"{s['id']}.flac")[0] for s in sentences]
            sr = sf.info(args.out / "duel" / voice / f"{sentences[0]['id']}.flac").samplerate
            heard, italian = listener.transcribe(waves, sr), listener.italian(waves, sr)
            for s, w, h, p in zip(sentences, waves, heard, italian):
                e = min((errors(h, s[k]) for k in ("text", "spoken")), key=lambda x: x["letters"])
                f.write(json.dumps({"voice": voice, "sentence": s["id"], "heard": h.strip(), "letters": round(e["letters"], 4),
                                    "words_wrong": e["words"], "p_italian": round(p, 5), "seconds": round(len(w) / sr, 2)},
                                   ensure_ascii=False) + "\n")  # fmt: skip
    (args.out / "duel" / "DONE").write_text(time.strftime("%H:%M:%S"))
    print("duel: scored", flush=True)


if __name__ == "__main__":
    main()
