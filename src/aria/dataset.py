"""Dataset preparation: from raw recordings to training data.

Each step is a separate command, which can be run again:

  download   transcriptions and audio (M-AILABS from Hugging Face or the original archive)
  prepare    text → phonemes; audio trimmed and normalized; train/validation/test split
  align      Italian wav2vec2: transcribes the audio (to discard wrong clips)
             and finds where each phoneme starts → the durations
  measure    pitch, voicing and energy of each frame
  summary    how many clips, how many hours, how many discarded and why

Usage:  uv run --group data python -m aria.dataset <step> --folder DATA [--limit N]

Result, inside DATA:
  manifest.jsonl      one row per clip: text, phonemes, durations, split, reason for discarding
  clip/<id>.wav       the trimmed, normalized audio (16 kHz for M-AILABS, 24 kHz for the synthetic voice)
  features/<id>.npz   f0, voiced, energy (one value every 10 ms)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from aria import audio

REPO = "z-uo/male-LJSpeech-italian"
ALIGNER_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-italian"  # Apache-2.0
SR = 16000
MARGIN = int(0.1 * SR)  # silence left before and after the speech
MAX_CER = 0.15  # above this fraction of wrong letters the clip is discarded
N_VALIDATION = 300
N_TEST = 300


# ---------------------------------------------------------------------------------------
# Support files
# ---------------------------------------------------------------------------------------


def read_manifest(folder: Path) -> list[dict]:
    with open(folder / "manifest.jsonl", encoding="utf-8") as f:
        return [json.loads(row) for row in f]


def write_manifest(folder: Path, rows: list[dict]) -> None:
    temporary = folder / "manifest.jsonl.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(folder / "manifest.jsonl")


# ---------------------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------------------


MAILABS_URL = "https://ics.tau-ceti.space/data/Training/stt_tts/it_IT.tgz"


def download_mailabs(folder: Path) -> None:
    """Downloads the original M-AILABS archive: a single 10 GB file with all the Italian.

    On Hugging Face these are 20,000 separate files, and without an account you get throttled
    ("too many requests"). Here there is a single request, and thanks to a pipe the male voice
    is extracted while downloading, without ever saving the whole archive to disk.
    """
    import subprocess

    raw, extracted = folder / "raw", folder / "mailabs"
    (raw / "wavs").mkdir(parents=True, exist_ok=True)
    extracted.mkdir(exist_ok=True)
    if not any(extracted.glob("**/by_book/male/*/*/metadata.csv")):  # if it's already there, don't download again
        # --no-same-owner: on some disks the files' owner can't be changed
        subprocess.run(f"curl -sL {MAILABS_URL} | tar xz --no-same-owner -C {extracted} --wildcards '*/by_book/male/*'",
                       shell=True, check=True)  # fmt: skip
    books: dict[str, list[Path]] = {}
    for meta in extracted.glob("**/by_book/male/*/*/metadata.csv"):
        books.setdefault(meta.parent.parent.name, []).append(meta)
    for reader, lists in books.items():
        print(f"reader {reader}: {len(lists)} books")
    reader = max(books, key=lambda l: sum(len(m.read_text(encoding='utf-8').splitlines()) for m in books[l]))
    rows = []
    for meta in sorted(books[reader]):
        rows += [r for r in meta.read_text(encoding="utf-8").splitlines() if r.strip()]
        for wav in (meta.parent / "wavs").glob("*.wav"):
            wav.replace(raw / "wavs" / wav.name)
    (raw / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"kept reader {reader}: {len(rows)} clips")


def download(folder: Path, limit: int | None = None) -> None:
    """Downloads only the Italian files: by mistake, the repository also contains English LJSpeech."""
    from huggingface_hub import hf_hub_download, snapshot_download

    raw = folder / "raw"
    hf_hub_download(REPO, "metadata.csv", repo_type="dataset", local_dir=raw)
    if limit:
        ids = [r.split("|")[0] for r in (raw / "metadata.csv").read_text(encoding="utf-8").splitlines()]
        schemas = [f"wavs/{i}.wav" for i in random.Random(0).sample(ids, limit)]
    else:
        schemas = ["wavs/*_f[0-9]*.wav"]  # the Italian files: book_chapter_author_fNNNNNN.wav
    snapshot_download(REPO, repo_type="dataset", local_dir=raw, allow_patterns=schemas, max_workers=16)
    print(f"downloaded {len(list((raw / 'wavs').glob('*_f*.wav')))} audio files into {raw}")


# ---------------------------------------------------------------------------------------
# 2. Prepare: text → phonemes, trimmed audio
# ---------------------------------------------------------------------------------------


def sequence(text: str):
    """From the transcription to three things that must stay in step:

    - phonemes: the sequence for the model, with "|" at the start, between words and at the end
      (they stand for pauses) and the punctuation;
    - letters: the string for the aligner, only letters without accents and "|" between words;
    - mapping: for each phoneme, the positions in `letters` of the letters it comes from.
      The phonemizer gives exactly this: each reading step says which letters produced which
      phonemes. Silent letters (h, the i of "ciao") go to the nearby phoneme.
    """
    from aria.phonemes import PUNCTUATION, Phoneme, stress_piece, split_sentence, explain_word
    from aria.letters import strip_accents
    from aria.normalize import normalize_text

    phonemes, mapping, letters = [Phoneme("|")], [[]], []
    for piece in split_sentence(normalize_text(text)):
        if piece in PUNCTUATION:
            phonemes.append(Phoneme(piece))
            mapping.append([])
            continue
        if len(phonemes) > 1 and phonemes[-1].symbol not in PUNCTUATION:
            phonemes.append(Phoneme("|"))
            mapping.append([])
        if letters:
            letters.append("|")
        pending: list[int] = []  # silent letters at the start of a word: they go to the next phoneme
        word_first = len(phonemes)
        for step in explain_word(stress_piece(piece)):
            indices = list(range(len(letters), len(letters) + len(step.letters)))
            letters.extend(strip_accents(step.letters))
            if not step.phonemes:
                if len(phonemes) > word_first:
                    mapping[-1].extend(indices)
                else:
                    pending.extend(indices)
                continue
            for phoneme in step.phonemes:
                phonemes.append(phoneme)
                mapping.append(pending + indices)
                pending = []
    if phonemes[-1].symbol not in PUNCTUATION:
        phonemes.append(Phoneme("|"))
        mapping.append([])
    return phonemes, "".join(letters), mapping


def trim_and_normalize(x: np.ndarray, sr: int = SR, target_db: float = -20.0) -> np.ndarray:
    """Removes long silences at the start and end (leaving 0.1 s) and brings speech RMS to target_db."""
    step, margin = audio.step_of(sr), int(0.1 * sr)
    energy = audio.energy_db(x, sr=sr)
    speech = np.nonzero(energy > energy.max() - 40)[0]
    start = max(speech[0] * step - margin, 0)
    end = min((speech[-1] + 1) * step + margin, len(x))
    y = x[start:end]
    loud = audio.energy_db(y, sr=sr) > energy.max() - 35
    rms = np.sqrt(np.mean(audio.windows(y, audio.scale(400, sr), step)[loud] ** 2))
    target_rms = 10 ** (target_db / 20.0)  # -20 dB -> 0.1
    y = y * (target_rms / max(rms, 1e-6))
    return y / max(1.0, np.abs(y).max() / 0.99)


def prepare(folder: Path, emotion_loudness: bool = False) -> None:
    """Text → phonemes; audio trimmed and normalized. The raw files decide the sample rate:
    16 kHz for M-AILABS, 24 kHz for the synthetic voice (aria.synthetic); all the same.
    With emotion_loudness=True, reads raw/check_log.jsonl and applies TARGET_RMS_DB per emotion."""
    raw = folder / "raw"
    (folder / "clip").mkdir(exist_ok=True)
    target_by_id: dict[str, float] = {}
    if emotion_loudness and (raw / "check_log.jsonl").exists():
        from aria.emotion import TARGET_RMS_DB

        with open(raw / "check_log.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    emo = rec.get("emotion", "neutral")
                    target_by_id[rec["id"]] = TARGET_RMS_DB.get(emo, -20.0)
    rows = []
    frequency = None
    for row in (raw / "metadata.csv").read_text(encoding="utf-8").splitlines():
        fields = row.split("|")
        clip_id, text = fields[0], fields[1]
        source = raw / "wavs" / f"{clip_id}.wav"
        if not source.exists():
            continue
        entry = {"id": clip_id, "text": text}
        phonemes, letters, _ = sequence(text)
        if not letters:
            entry["discarded"] = "empty text"
        else:
            x, sr = audio.read_wav(source)
            frequency = frequency or sr
            assert sr == frequency, f"{source}: {sr} Hz, the other clips are {frequency} Hz"
            y = trim_and_normalize(x, sr, target_db=target_by_id.get(clip_id, -20.0))
            audio.write_wav(folder / "clip" / f"{clip_id}.wav", y, sr)
            entry["seconds"] = round(len(y) / sr, 3)
            entry["phonemes"] = [str(f) for f in phonemes]
        rows.append(entry)

    good_ones = sorted(r["id"] for r in rows if "discarded" not in r)
    random.Random(0).shuffle(good_ones)
    n_val = min(N_VALIDATION, len(good_ones) // 10)
    n_test = min(N_TEST, len(good_ones) // 10)
    split = {i: "validation" for i in good_ones[:n_val]} | {i: "test" for i in good_ones[n_val : n_val + n_test]}
    for r in rows:
        if "discarded" not in r:
            r["split"] = split.get(r["id"], "train")
    write_manifest(folder, rows)
    print(f"prepared {len(good_ones)} clips ({n_val} validation, {n_test} test), discarded {len(rows) - len(good_ones)}")


# ---------------------------------------------------------------------------------------
# 3. Align: when does each phoneme start?
# ---------------------------------------------------------------------------------------

# The aligner knows accented letters; we add up the probabilities of the variants
# (e, è, é → e), so it doesn't matter whether the text has the accent or not.
CHARACTERS = "|'abcdefghijklmnopqrstuvwxyz"
VARIANTS = {"a": "àá", "e": "èé", "i": "ìí", "o": "òó", "u": "ùú", "s": "š"}


def ctc_align(logp: np.ndarray, target: list[int], empty: int) -> tuple[np.ndarray, float]:
    """CTC forced alignment (Viterbi algorithm).

    Every 20 ms the aligner gives the probability of each letter and of a "blank" symbol (no
    new letter). We already know the text: we look for the most likely path that "says"
    exactly those letters, in that order.
    Returns the frame where each letter starts and the path's mean log-probability.
    """
    T, L = len(logp), len(target)
    S = 2 * L + 1  # states: blank, letter 1, blank, letter 2, ..., blank
    states = np.full(S, empty)
    states[1::2] = target
    MINUS_INF = -1e30
    jump = np.zeros(S, bool)  # the blank between two letters can be skipped only if they differ
    jump[3::2] = states[3::2] != states[1:-2:2]

    score = np.full(S, MINUS_INF)
    score[0] = logp[0, empty]
    score[1] = logp[0, states[1]]
    provenance = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        candidate_list = np.stack([
            score,
            np.concatenate([[MINUS_INF], score[:-1]]),
            np.where(jump, np.concatenate([[MINUS_INF, MINUS_INF], score[:-2]]), MINUS_INF),
        ])  # fmt: skip
        provenance[t] = np.argmax(candidate_list, axis=0)
        score = candidate_list.max(axis=0) + logp[t, states]

    s = S - 1 if score[S - 1] > score[S - 2] else S - 2
    if score[s] < MINUS_INF / 2:
        raise ValueError("audio too short for the text")
    final = score[s]
    path = np.empty(T, dtype=int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(provenance[t, s])  # int(): provenance is int8, and s can exceed 127
    starts = np.array([np.argmax(path == 2 * l + 1) for l in range(L)])
    return starts, float(final / T)


def edit_distance(a: str, b: str) -> int:
    """How many letters must be changed, removed or added to go from a to b."""
    row = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        new_row = np.empty_like(row)
        new_row[0] = i
        for j, cb in enumerate(b, 1):
            new_row[j] = min(row[j] + 1, new_row[j - 1] + 1, row[j - 1] + (ca != cb))
        row = new_row
    return int(row[-1])


def durations(letter_starts: np.ndarray, mapping: list[list[int]], phonemes: list[str], energy: np.ndarray) -> list[int]:
    """From the letter starts (20 ms frames) to the duration of each phoneme (10 ms frames).

    - a phoneme starts where its first letter starts;
    - a pause ("|" or punctuation) takes the silent frames before the next word;
    - the durations add up to exactly the number of frames in the clip.
    """
    n = len(energy)
    silence = energy < energy.max() - 35
    starts = [None] * len(phonemes)
    starts[0] = 0
    for k, letters in enumerate(mapping):
        if letters:
            starts[k] = min(int(2 * letter_starts[letters[0]]), n - 1)
    # phonemes born from the same letters (x = k s): split the time into equal parts
    k = 1
    while k < len(phonemes):
        if starts[k] is not None:
            j = k
            while j + 1 < len(phonemes) and starts[j + 1] == starts[k] and mapping[j + 1]:
                j += 1
            if j > k:
                end = next((starts[m] for m in range(j + 1, len(phonemes)) if starts[m] is not None), n)
                step = max((end - starts[k]) / (j - k + 1), 1)
                for m in range(k, j + 1):
                    starts[m] = int(starts[k] + (m - k) * step)
            k = j + 1
        else:
            k += 1
    # pauses: in the stretch between two words, look for the longest piece of silence. The pause
    # takes that silence, and the next word starts right after. (The aligner sometimes starts a
    # word a few hundredths late: its boundary can't be trusted.)
    for k in range(1, len(phonemes)):
        if starts[k] is None:
            m = next((m for m in range(k + 1, len(phonemes)) if starts[m] is not None), None)
            following = starts[m] if m is not None else n
            previous = max(i for i in starts[:k] if i is not None)
            best, run_start = (following, following), None
            for t in range(previous + 2, following + 1):
                if t < following and silence[t]:
                    run_start = t if run_start is None else run_start
                elif run_start is not None:
                    if t - run_start > best[1] - best[0]:
                        best = (run_start, t)
                    run_start = None
            if best[1] - best[0] >= 3:  # at least 30 ms of silence
                starts[k] = best[0]
                if m is not None:
                    starts[m] = best[1]
            else:
                starts[k] = following
    # starts always move forward: at least 1 frame per real phoneme (pauses may have 0)
    for k in range(1, len(phonemes)):
        minimum = 0 if mapping[k - 1] == [] else 1
        starts[k] = max(starts[k], starts[k - 1] + minimum)
    starts = np.minimum(starts, n)
    return np.diff(np.append(starts, n)).tolist()


def align(folder: Path) -> None:
    import torch
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2ForCTC.from_pretrained(ALIGNER_MODEL).to(device).eval()
    if device == "cuda":
        model = model.half()
    vocabulary = Wav2Vec2CTCTokenizer.from_pretrained(ALIGNER_MODEL).get_vocab()
    empty = vocabulary["<pad>"]
    groups = [[vocabulary[c]] + [vocabulary[v] for v in VARIANTS.get(c, "") if v in vocabulary] for c in CHARACTERS]

    rows = read_manifest(folder)
    todo = [r for r in rows if "discarded" not in r]
    for number, r in enumerate(todo, 1):
        x, sr = audio.read_wav(folder / "clip" / f"{r['id']}.wav")
        x16 = audio.resample(x, sr, SR)  # wav2vec2 listens at 16 kHz
        inputs = torch.tensor((x16 - x16.mean()) / np.sqrt(x16.var() + 1e-7))[None].to(device)
        with torch.inference_mode():
            logit = model(inputs.to(model.dtype)).logits[0].float()
        logp_all = torch.log_softmax(logit, dim=-1).cpu().numpy()
        # columns: 0 = blank, then one group for each character of CHARACTERS
        logp = np.stack([logp_all[:, empty]] + [np.logaddexp.reduce(logp_all[:, g], axis=1) for g in groups], 1)

        phonemes, letters, mapping = sequence(r["text"])
        # transcription: the most likely letter in each frame, without repeats or blanks
        most_likely = np.argmax(logp, axis=1)
        heard = "".join(
            CHARACTERS[c - 1] for k, c in enumerate(most_likely) if c and (k == 0 or c != most_likely[k - 1])
        ).strip("|")
        r["heard"] = heard.replace("|", " ")
        r["cer"] = round(edit_distance(heard.replace("'", ""), letters) / len(letters), 4)
        try:
            starts, confidence = ctc_align(logp, [CHARACTERS.index(c) + 1 for c in letters], 0)
        except ValueError as error:
            r["discarded"] = str(error)
            continue
        r["confidence"] = round(confidence, 4)
        r["durations"] = durations(starts, mapping, r["phonemes"], audio.energy_db(x, sr=sr))
        if any(d == 0 and m for d, m in zip(r["durations"], mapping)):
            r["discarded"] = "alignment impossible (a phoneme with no duration)"
        elif r["cer"] > MAX_CER:
            r["discarded"] = f"the text does not match the audio (CER {r['cer']:.0%})"
        if number % 500 == 0 or number == len(todo):
            print(f"aligned {number}/{len(todo)}")
            write_manifest(folder, rows)
    write_manifest(folder, rows)


# ---------------------------------------------------------------------------------------
# 4. Measure: pitch, voicing, energy
# ---------------------------------------------------------------------------------------


def available_cpus() -> int:
    """The CPUs we can really use. In a container (such as a Runpod pod) cpu_count() returns
    those of the whole machine: the real limit is in the cgroup's cpu.max file."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def _measure_one(arguments: tuple[Path, str]) -> None:
    from aria.synth import clean_pitch

    folder, clip_id = arguments
    x, sr = audio.read_wav(folder / "clip" / f"{clip_id}.wav")
    f0, voiced = clean_pitch(*audio.pitch(x, sr))
    np.savez_compressed(
        folder / "features" / f"{clip_id}.npz",
        f0=f0.astype(np.float32),
        voiced=voiced,
        energy=audio.energy_db(x, sr=sr).astype(np.float32),
    )


def measure(folder: Path) -> None:
    (folder / "features").mkdir(exist_ok=True)
    ids = [r["id"] for r in read_manifest(folder) if "discarded" not in r]
    with Pool(available_cpus()) as pool:
        for number, _ in enumerate(pool.imap_unordered(_measure_one, [(folder, i) for i in ids], 16), 1):
            if number % 2000 == 0 or number == len(ids):
                print(f"measured {number}/{len(ids)}")


# ---------------------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------------------


def summary(folder: Path) -> None:
    rows = read_manifest(folder)
    good_ones = [r for r in rows if "discarded" not in r and "durations" in r]
    print(f"total clips: {len(rows)}   good: {len(good_ones)}   discarded: {len(rows) - len(good_ones)}")
    reasons: dict[str, int] = {}
    for r in rows:
        if "discarded" in r:
            key = r["discarded"].split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    for reason, count in sorted(reasons.items(), key=lambda m: -m[1]):
        print(f"   {count:>6}  {reason}")
    for split in ("train", "validation", "test"):
        part = [r for r in good_ones if r["split"] == split]
        print(f"{split:<12} {len(part):>6} clips  {sum(r['seconds'] for r in part) / 3600:6.2f} hours")
    if good_ones:
        cer = np.array([r["cer"] for r in good_ones])
        print(f"CER of the good clips: median {np.median(cer):.1%}, 95th percentile {np.percentile(cer, 95):.1%}")
        counts: dict[str, int] = {}
        for r in good_ones:
            for f in r["phonemes"]:
                base = f.replace("ˈ", "").replace("ː", "")
                counts[base] = counts.get(base, 0) + 1
        print("phonemes:", "  ".join(f"{f}:{n}" for f, n in sorted(counts.items(), key=lambda c: -c[1])))


def show_alignment(folder: Path, clip_id: str, png: Path | None = None) -> None:
    """Draws a clip's spectrogram with the phoneme boundaries found by the aligner."""
    import matplotlib.pyplot as plt

    r = next(r for r in read_manifest(folder) if r["id"] == clip_id)
    x, sr = audio.read_wav(folder / "clip" / f"{clip_id}.wav")
    S = audio.spectrogram(x, sr=sr)
    fig, ax = plt.subplots(figsize=(max(11, len(x) / sr * 2.2), 4))
    ax.imshow(S.T, origin="lower", aspect="auto", cmap="magma", extent=[0, len(x) / sr, 0, sr / 2],
              vmin=S.max() - 80, vmax=S.max())  # fmt: skip
    ax.set_ylim(0, 5000)
    t = 0
    for phoneme, d in zip(r["phonemes"], r["durations"]):
        ax.axvline(t / 100, color="white", lw=0.6, alpha=0.7)
        ax.text((t + d / 2) / 100, 4600, phoneme, color="cyan" if phoneme not in "|,.;:?!…" else "yellow",
                ha="center", fontsize=9)  # fmt: skip
        t += d
    ax.set_title(r["text"][:120])
    ax.set_xlabel("time (s)")
    plt.tight_layout()
    if png:
        plt.savefig(png, dpi=90)
        plt.close()
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.dataset", description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["download", "prepare", "align", "measure", "summary", "all"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="download only N random clips (for trials)")
    parser.add_argument("--source", choices=["hf", "mailabs", "synthetic"], default="hf",
                        help="hf: single files from Hugging Face · mailabs: the original archive, one file · "
                        "synthetic: the raw files were already written by aria.synthetic generate")  # fmt: skip
    parser.add_argument("--emotion-loudness", action="store_true",
                        help="preserve per-emotion target loudness (TARGET_RMS_DB) instead of flat -20 dB")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    steps = ["download", "prepare", "align", "measure", "summary"] if args.step == "all" else [args.step]
    for step in steps:
        print(f"=== {step}")
        if step == "download" and args.source == "synthetic":
            print("nothing to download: the raw files were already written by aria.synthetic generate")
        elif step == "download" and args.source == "mailabs":
            download_mailabs(args.folder)
        elif step == "download":
            download(args.folder, args.limit)
        elif step == "prepare":
            prepare(args.folder, emotion_loudness=args.emotion_loudness)
        else:
            globals()[step](args.folder)


if __name__ == "__main__":
    main()
