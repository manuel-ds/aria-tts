"""Emotion pilot for the voice-7 candidates: can a native-sounding designed voice also act?

    python scripts/voice7_emotions.py --out OUT --emotions emotions.json --voices en_native_7 en_native_4

Method "identity swap" (it won the November pilot): VoiceDesign creates an emotional
"actress" (the candidates' own description + an emotional style) reading an emotional text;
Qwen Base then clones that performance but with the speaker embedding (the timbre) of the
candidate. Baseline "text only": the candidate's neutral clone reads the same sentences, so
only the words carry the emotion. Whisper large-v3 checks the words; Qwen's speaker encoder
says how close each clip stays to the candidate's own voice (cosine of the x-vectors).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
from voice7_pilot import BASE_MODEL, DESCRIPTIONS, DESIGN_MODEL, Listener, errors, mono  # noqa: E402

ACTRESSES = 6  # emotional references per emotion


def design_actresses(out: Path, emotions: dict) -> None:
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(DESIGN_MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    folder = out / "emo" / "actresses"
    folder.mkdir(parents=True, exist_ok=True)
    for k, (emotion, e) in enumerate(emotions.items()):
        if all((folder / f"{emotion}_{i}.flac").exists() for i in range(ACTRESSES)):
            continue
        torch.manual_seed(2000 + k)
        instruct = DESCRIPTIONS["en_native"] + " " + e["style"]
        waves, sr = model.generate_voice_design(text=[e["reference_spoken"]] * ACTRESSES, language=["Italian"] * ACTRESSES,
                                                instruct=[instruct] * ACTRESSES)  # fmt: skip
        for i, w in enumerate(waves):
            sf.write(folder / f"{emotion}_{i}.flac", mono(w), sr)
        print(f"actresses: {emotion} ×{ACTRESSES}", flush=True)


def clone(out: Path, emotions: dict, voices: list[str]) -> None:
    from qwen_tts import Qwen3TTSModel

    info = json.loads((out / "voices.json").read_text())
    model = Qwen3TTSModel.from_pretrained(BASE_MODEL, device_map="cuda:0", dtype=torch.bfloat16)
    embeddings = {}
    for voice in voices:
        ref, sr = sf.read(out / info[voice]["reference"])
        own = model.create_voice_clone_prompt(ref_audio=(mono(ref), sr), ref_text=info[voice]["reference_text"])
        embeddings[voice] = own[0].ref_spk_embedding.detach().float().cpu()
        for emotion, e in emotions.items():
            texts = [t["spoken"] for t in e["tests"]]
            takes = {"text_only": own}
            for i in range(ACTRESSES):
                a, sr_a = sf.read(out / "emo" / "actresses" / f"{emotion}_{i}.flac")
                prompt = model.create_voice_clone_prompt(ref_audio=(mono(a), sr_a), ref_text=e["reference_spoken"])
                prompt[0].ref_spk_embedding = own[0].ref_spk_embedding.clone()  # her acting, our voice
                takes[f"swap{i}"] = prompt
            for name, prompt in takes.items():
                folder = out / "emo" / voice / emotion / name
                if all((folder / f"{t['id']}.flac").exists() for t in e["tests"]):
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(3)
                waves, sr_w = model.generate_voice_clone(text=texts, language=["Italian"] * len(texts), voice_clone_prompt=prompt)
                for t, w in zip(e["tests"], waves):
                    sf.write(folder / f"{t['id']}.flac", mono(w), sr_w)
            print(f"clone: {voice} {emotion} done", flush=True)
    # how close each clip stays to the candidate's own timbre
    sims = {}
    for path in sorted((out / "emo").glob("en_*/*/*/*.flac")):
        voice = path.parts[-4]
        w, sr = sf.read(path)
        x = model.create_voice_clone_prompt(ref_audio=(mono(w), sr), x_vector_only_mode=True)[0].ref_spk_embedding
        sims[str(path.relative_to(out / "emo"))] = round(float(torch.nn.functional.cosine_similarity(
            x.detach().float().cpu().flatten(), embeddings[voice].flatten(), dim=0)), 4)  # fmt: skip
    (out / "emo" / "similarity.json").write_text(json.dumps(sims, indent=1))


def score(out: Path, emotions: dict) -> None:
    listener = Listener()
    tests = {t["id"]: t for e in emotions.values() for t in e["tests"]}
    paths = sorted((out / "emo").glob("en_*/*/*/*.flac"))
    with open(out / "emo" / "scores.jsonl", "w", encoding="utf-8") as f:
        for i in range(0, len(paths), 16):
            chunk = paths[i : i + 16]
            waves = [sf.read(p)[0] for p in chunk]
            sr = sf.info(chunk[0]).samplerate
            heard, italian = listener.transcribe(waves, sr), listener.italian(waves, sr)
            for p, w, h, pi in zip(chunk, waves, heard, italian):
                t = tests[p.stem]
                e = min((errors(h, t[k]) for k in ("text", "spoken")), key=lambda x: x["letters"])
                f.write(json.dumps({"clip": str(p.relative_to(out / "emo")), "heard": h.strip(), "words_wrong": e["words"],
                                    "p_italian": round(pi, 5), "seconds": round(len(w) / sr, 2)}, ensure_ascii=False) + "\n")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--emotions", type=Path, required=True)
    parser.add_argument("--voices", nargs="+", required=True)
    args = parser.parse_args()
    emotions = json.loads(args.emotions.read_text())
    design_actresses(args.out, emotions)
    torch.cuda.empty_cache()
    clone(args.out, emotions, args.voices)
    torch.cuda.empty_cache()
    score(args.out, emotions)
    (args.out / "emo" / "DONE").write_text(time.strftime("%H:%M:%S"))
    print("emotions: done", flush=True)


if __name__ == "__main__":
    main()
