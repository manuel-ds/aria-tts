"""Two-stage emotional dataset generator for Aria v2:
  1. stage1:     Qwen3-TTS VoiceDesign (batched) + Whisper CER check (<= 5%) -> stage1_wavs/
  2. convert:    ChatterboxVC (MIT, 24 kHz) -> raw/wavs/ (target: voice6_reference.flac)
  3. filter_ser: emotion2vec+ large checks every converted clip -> keeps genuinely emotional clips
                 and writes raw/metadata.csv + raw/check_log.jsonl ready for `aria.dataset all`.

Every stage is resumable and runs in its own clean venv so packages never clash.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from aria.emotion import VOICEDESIGN_PROMPTS
from aria.exam import errors
from aria.synthetic import Listener, read_jsonl

SR = 24000
SER_MAP = {
    "joy": "happy",
    "anger": "angry",
    "sadness": "sad",
    "fear": "fearful",
    "neutral": "neutral",
}


def save_wav_24k(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SR:
        import torchaudio

        wav = torchaudio.functional.resample(torch.from_numpy(wav)[None], sr, SR)[0].numpy()
    sf.write(str(path), wav, SR)


def run_stage1(
    sentences_path: Path, folder: Path, batch: int = 16, threshold: float = 0.05, attempts: int = 2
) -> None:
    from qwen_tts import Qwen3TTSModel

    s1_dir = folder / "stage1_wavs"
    s1_dir.mkdir(parents=True, exist_ok=True)
    log_path = folder / "stage1_log.jsonl"
    done = {r["id"]: r for r in read_jsonl(log_path)} if log_path.exists() else {}
    todo = [r for r in read_jsonl(sentences_path) if r["id"] not in done]
    print(f"stage1: {len(todo)} sentences to generate ({len(done)} already done)", flush=True)
    if not todo:
        return

    # Group by emotion and similar length for efficient batching
    todo.sort(key=lambda r: (r["emotion"], len(r["spoken"])))
    groups = []
    for r in todo:
        if groups and len(groups[-1]) < batch and groups[-1][0]["emotion"] == r["emotion"]:
            groups[-1].append(r)
        else:
            groups.append([r])

    vd = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    listener = Listener()

    t0, kept_n, disc_n = time.time(), 0, 0
    for g_idx, group in enumerate(groups):
        emo = group[0]["emotion"]
        prompt = VOICEDESIGN_PROMPTS[emo]
        best: dict[str, dict] = {}
        tries: dict[str, int] = {}
        for attempt in range(1 + attempts):
            rem = [r for r in group if r["id"] not in best or best[r["id"]]["cer"] > threshold]
            if not rem:
                break
            torch.manual_seed(10000 * attempt + g_idx * batch + rem[0].get("take", 0) * 997)
            wavs, sr = vd.generate_voice_design(
                text=[r["spoken"] for r in rem],
                language=["Italian"] * len(rem),
                instruct=[prompt] * len(rem),
            )
            heard_list = listener.transcribe([np.asarray(w, dtype=np.float32) for w in wavs], sr)
            for r, w, heard in zip(rem, wavs, heard_list):
                cer = errors(heard, r["spoken"])["cer"]
                tries[r["id"]] = attempt + 1
                if r["id"] not in best or cer < best[r["id"]]["cer"]:
                    best[r["id"]] = {"wave": np.asarray(w, dtype=np.float32), "sr": sr, "cer": cer, "heard": heard}

        with open(log_path, "a", encoding="utf-8") as logf:
            for r in group:
                b = best[r["id"]]
                kept = b["cer"] <= threshold
                if kept:
                    save_wav_24k(s1_dir / f"{r['id']}.wav", b["wave"], b["sr"])
                    kept_n += 1
                else:
                    disc_n += 1
                rec = {
                    "id": r["id"],
                    "emotion": r["emotion"],
                    "origin": r["origin"],
                    "text": r["text"],
                    "spoken": r["spoken"],
                    "cer": round(b["cer"], 4),
                    "heard": b["heard"],
                    "attempts": tries[r["id"]],
                    "kept": kept,
                }
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if (g_idx + 1) % 10 == 0 or g_idx == len(groups) - 1:
            dt = time.time() - t0
            print(f"  group {g_idx+1}/{len(groups)} · kept {kept_n}, discarded {disc_n} ({dt/60:.1f} min)", flush=True)


def run_convert(ref: Path, folder: Path) -> None:
    from chatterbox.vc import ChatterboxVC

    s1_dir = folder / "stage1_wavs"
    wavs_dir = folder / "raw" / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    ref_wav = folder / "voice6_ref.wav"
    rx, rsr = sf.read(str(ref))
    save_wav_24k(ref_wav, rx, rsr)

    records = [r for r in read_jsonl(folder / "stage1_log.jsonl") if r.get("kept")]
    todo = [r for r in records if not (wavs_dir / f"{r['id']}.wav").exists() and (s1_dir / f"{r['id']}.wav").exists()]
    print(f"convert (ChatterboxVC): {len(todo)} clips to convert ({len(records) - len(todo)} already done)", flush=True)
    if todo:
        vc = ChatterboxVC.from_pretrained(device="cuda")
        t0 = time.time()
        for i, r in enumerate(todo, 1):
            torch.manual_seed(0)
            wav = vc.generate(audio=str(s1_dir / f"{r['id']}.wav"), target_voice_path=str(ref_wav))
            arr = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav)
            save_wav_24k(wavs_dir / f"{r['id']}.wav", arr, getattr(vc, "sr", SR))
            if i % 100 == 0 or i == len(todo):
                print(f"  converted {i}/{len(todo)} ({(time.time()-t0)/60:.1f} min)", flush=True)

    # Write initial metadata.csv and check_log.jsonl (filter_ser will refine them next)
    _write_raw_manifests(folder, records)


def run_filter_ser(folder: Path, min_score: float = 0.25, max_neutral: float = 0.55) -> None:
    """Scores every converted clip with emotion2vec+ large and discards flat/mismatched takes."""
    from funasr import AutoModel

    records = [r for r in read_jsonl(folder / "stage1_log.jsonl") if r.get("kept")]
    wavs_dir = folder / "raw" / "wavs"
    records = [r for r in records if (wavs_dir / f"{r['id']}.wav").exists()]
    print(f"filter_ser (emotion2vec+ large): scoring {len(records)} clips", flush=True)

    ser = AutoModel(model="iic/emotion2vec_plus_large", device="cuda")
    kept, dropped = [], []
    per_emo: dict[str, list[int]] = {}
    t0 = time.time()

    for i, r in enumerate(records, 1):
        wav_path = wavs_dir / f"{r['id']}.wav"
        res = ser.generate(input=str(wav_path), granularity="utterance", extract_embedding=False)
        labels = [lb.split("/")[-1].strip().lower() for lb in res[0]["labels"]]
        scores = [float(sc) for sc in res[0]["scores"]]
        score_map = dict(zip(labels, scores))
        top_idx = int(np.argmax(scores))
        top_label, top_score = labels[top_idx], scores[top_idx]

        emo = r["emotion"]
        target_ser = SER_MAP[emo]
        target_score = score_map.get(target_ser, 0.0)
        neutral_score = score_map.get("neutral", 0.0)

        if emo == "neutral":
            ok = (top_label == "neutral") or (neutral_score >= 0.40)
        else:
            ok = (top_label == target_ser) or (target_score >= min_score and neutral_score < max_neutral)

        enriched = r | {
            "ser_top": top_label,
            "ser_top_score": round(top_score, 4),
            "ser_score": round(target_score, 4),
            "ser_neutral": round(neutral_score, 4),
            "ser_kept": ok,
        }
        per_emo.setdefault(emo, [0, 0])[0 if ok else 1] += 1
        if ok:
            kept.append(enriched)
        else:
            dropped.append(enriched)
            wav_path.unlink(missing_ok=True)
        if i % 200 == 0 or i == len(records):
            print(f"  scored {i}/{len(records)} · kept {len(kept)}, dropped {len(dropped)} ({(time.time()-t0)/60:.1f} min)", flush=True)

    print("SER pass rates:", ", ".join(f"{e} {k}/{k+d} ({100*k/max(k+d,1):.0f}%)" for e, (k, d) in sorted(per_emo.items())), flush=True)
    with open(folder / "ser_report.jsonl", "w", encoding="utf-8") as f:
        for r in kept + dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _write_raw_manifests(folder, kept)


def _write_raw_manifests(folder: Path, records: list[dict]) -> None:
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "metadata.csv", "w", encoding="utf-8") as mf, open(raw / "check_log.jsonl", "w", encoding="utf-8") as cf:
        for r in records:
            mf.write(f"{r['id']}|{r['text']}\n")
            cf.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} entries to {raw / 'metadata.csv'} and check_log.jsonl", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("stage1")
    s1.add_argument("--sentences", type=Path, required=True)
    s1.add_argument("--folder", type=Path, required=True)
    s1.add_argument("--batch", type=int, default=16)
    s1.add_argument("--threshold", type=float, default=0.05)
    s2 = sub.add_parser("convert")
    s2.add_argument("--ref", type=Path, required=True)
    s2.add_argument("--folder", type=Path, required=True)
    s3 = sub.add_parser("filter-ser")
    s3.add_argument("--folder", type=Path, required=True)
    s3.add_argument("--min-score", type=float, default=0.25)
    s3.add_argument("--max-neutral", type=float, default=0.55)
    args = p.parse_args()
    if args.cmd == "stage1":
        run_stage1(args.sentences, args.folder, batch=args.batch, threshold=args.threshold)
    elif args.cmd == "convert":
        run_convert(args.ref, args.folder)
    else:
        run_filter_ser(args.folder, min_score=args.min_score, max_neutral=args.max_neutral)


if __name__ == "__main__":
    main()
