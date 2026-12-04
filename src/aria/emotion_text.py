"""Reading the emotion of a sentence from its words: a tiny linear classifier, like fastText.

    uv run python -m aria.emotion_text "Sono due ore che aspetto, è inaccettabile!"
    uv run python -m aria.emotion_text train          # rebuilds resources/emotion_words.*
    uv run python -m aria.emotion_text exam           # accuracy on the two held-out exams

Why not the network's own head? Aria's encoder reads SOUNDS, not words: averaged over a sentence
they are almost a bag of syllables, and a head trained on them learns shortcuts ("a question with
'ti' = anger"). On sentences in styles it had never seen it got 68–75% right. This classifier sees
the words themselves and pieces of words (so it also guesses unseen forms: "arrabbiatissima"),
and gets 87% right on the same exam, with 82,000 numbers (about 80 KB).

How it reads (demo/js/emotion.js does exactly the same):
  1. lower case; words = runs of letters/digits, plus "!" and "?" as words of their own;
  2. features: each word, each pair of neighbouring words, and the 3-, 4- and 5-letter pieces of
     each word (with a space at both ends, so beginnings and endings are visible);
  3. each feature goes into one of 8,192 "buckets" chosen by a hash (FNV-1a), words and pieces
     in two separate halves: no vocabulary to store, any word has a place;
  4. counts become 1 + log(count) and each half is scaled to length 1;
  5. five scores (neutral, joy, anger, sadness, fear) = weights · features + bias → softmax.

Trained on the emotional sentences of data/synthetic (written for Aria), neutral sentences from
Common Voice (CC0) and the M-AILABS novels (public domain). Exams: emotions/test.jsonl (the 100
sentences of the listening pilots) and emotions/wild_test.jsonl (60 sentences in other styles),
never used for training.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import unicodedata
from functools import cache
from pathlib import Path

import numpy as np

CLASSES = ["neutral", "joy", "anger", "sadness", "fear"]
HALF = 8192  # buckets for words (and word pairs), and as many for pieces of words
TOKEN = re.compile(r"[^\W_]+|[!?]")
RESOURCES = Path(__file__).parent / "resources"
WEIGHTS, META = RESOURCES / "emotion_words.bin", RESOURCES / "emotion_words.json"
FOLDER = Path("data/synthetic")
ITALIAN = {"gioia": "joy", "tristezza": "sadness", "rabbia": "anger", "paura": "fear", "calma": "neutral"}


def fnv1a(text: str) -> int:
    """32-bit FNV-1a hash of the UTF-8 bytes: simple, and identical in JavaScript."""
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def words(text: str) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFC", text).lower().replace("’", "'"))


def features(text: str, half: int = HALF) -> dict[int, float]:
    """The sentence as a sparse vector: {bucket: value}."""
    ws = words(text)
    parts: list[dict[int, int]] = [{}, {}]
    for i, w in enumerate(ws):
        for f in [f"w:{w}"] + ([f"b:{ws[i - 1]} {w}"] if i else []):
            k = fnv1a(f) % half
            parts[0][k] = parts[0].get(k, 0) + 1
        if w in ("!", "?"):
            continue
        padded = f" {w} "
        for n in (3, 4, 5):
            for j in range(len(padded) - n + 1):
                k = half + fnv1a("c:" + padded[j : j + n]) % half
                parts[1][k] = parts[1].get(k, 0) + 1
    out: dict[int, float] = {}
    for part in parts:
        values = {k: 1 + math.log(c) for k, c in part.items()}
        norm = math.sqrt(sum(v * v for v in values.values())) or 1.0
        out.update({k: v / norm for k, v in values.items()})
    return out


class TextEmotion:
    """The trained classifier (weights in resources/emotion_words.bin, int8 per class)."""

    def __init__(self, weights: Path = WEIGHTS, meta: Path = META):
        info = json.loads(meta.read_text(encoding="utf-8"))
        self.half, self.classes = info["half"], info["classes"]
        q = np.fromfile(weights, dtype=np.int8).reshape(2 * self.half, len(self.classes))
        self.w = q.astype(np.float32) * np.array(info["scales"], dtype=np.float32)
        self.b = np.array(info["bias"], dtype=np.float32)

    def probs(self, text: str) -> dict[str, float]:
        z = self.b.copy()
        for k, v in features(text, self.half).items():
            z += v * self.w[k]
        e = np.exp(z - z.max())
        return dict(zip(self.classes, (e / e.sum()).tolist()))

    def vector(self, text: str) -> tuple[float, float, float, float]:
        """The emotion for the model: (joy, anger, sadness, fear), each the class probability."""
        p = self.probs(text)
        return tuple(round(p[c], 4) for c in ("joy", "anger", "sadness", "fear"))  # type: ignore[return-value]


@cache
def default() -> TextEmotion:
    return TextEmotion()


# ---------------------------------------------------------------------------------------
# Training (on the Mac, a few seconds)
# ---------------------------------------------------------------------------------------


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _key(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def exams(folder: Path = FOLDER) -> dict[str, list[tuple[str, int]]]:
    out = {"pilot": [(r["text"], CLASSES.index(ITALIAN[r["emotion"]])) for r in _jsonl(folder / "emotions/test.jsonl")]}
    wild = folder / "emotions/wild_test.jsonl"
    if wild.exists():
        out["wild"] = [(r["text"], CLASSES.index(r["emotion"])) for r in _jsonl(wild)]
    return out


def training_sentences(folder: Path = FOLDER, n_neutral: int = 3000, seed: int = 0) -> list[tuple[str, int]]:
    """The labelled sentences, without the exams'. A "decoupled" clip has a neutral text."""
    held = {_key(t) for ex in exams(folder).values() for t, _ in ex}
    data: dict[str, int] = {}
    for name in ("emotions.jsonl", "emotions_v2.jsonl", "emotions_paired.jsonl"):
        if (folder / name).exists():
            for r in _jsonl(folder / name):
                emotion = "neutral" if r.get("origin") == "decoupled" or r["emotion"] == "calm" else r["emotion"]
                data.setdefault(r["text"], CLASSES.index(emotion))
    for italian, emotion in ITALIAN.items():
        path = folder / f"emotions/{italian}.txt"
        if path.exists():
            for t in path.read_text(encoding="utf-8").splitlines():
                if t.strip():
                    data[t.strip()] = CLASSES.index(emotion)
    if (folder / "emotions/text_only.jsonl").exists():
        for r in _jsonl(folder / "emotions/text_only.jsonl"):
            data[r["text"]] = CLASSES.index(r["emotion"])
    neutral = [r["text"] for r in _jsonl(folder / "sentences.jsonl") if r["origin"] == "cv"]
    random.Random(seed).shuffle(neutral)
    for t in neutral[:n_neutral]:
        data.setdefault(t, 0)
    return [(t, y) for t, y in data.items() if _key(t) not in held]


def train(sentences: list[tuple[str, int | list[float]]], half: int = HALF, l2: float = 3e-5, epochs: int = 60,
          seed: int = 0, sample_weights: list[float] | None = None):
    """Multinomial logistic regression with balanced classes and L2, with PyTorch. l2 = 3e-5 was
    chosen on a validation split of the training sentences (balanced accuracy), not on the exams.

    A label is a class number (a sentence labelled by hand) or five probabilities (a sentence
    labelled by the teacher, scripts/emotion_teacher.py): the loss is the cross-entropy with the
    target probabilities, each class weighted by how rare it is in the targets."""
    import torch

    torch.manual_seed(seed)
    feats = [features(t, half) for t, _ in sentences]
    eye = torch.eye(len(CLASSES))
    targets = torch.stack([eye[lab] if isinstance(lab, int) else torch.tensor(lab, dtype=torch.float32)
                           for _, lab in sentences])  # fmt: skip
    targets = targets / targets.sum(1, keepdim=True)
    sw = torch.ones(len(sentences)) if sample_weights is None else torch.tensor(sample_weights, dtype=torch.float32)
    idx = [torch.tensor(list(f.keys()), dtype=torch.long) for f in feats]
    val = [torch.tensor(list(f.values()), dtype=torch.float32) for f in feats]
    offsets = torch.tensor([0] + [len(i) for i in idx[:-1]]).cumsum(0)
    flat_i, flat_v = torch.cat(idx), torch.cat(val)
    bag = torch.nn.EmbeddingBag(2 * half, len(CLASSES), mode="sum")
    torch.nn.init.zeros_(bag.weight)
    bias = torch.nn.Parameter(torch.zeros(len(CLASSES)))
    mass = (targets * sw[:, None]).sum(0)
    class_weight = mass.sum() / (len(CLASSES) * mass.clamp_min(1e-6))
    weighted = targets * class_weight * sw[:, None]  # each target probability times its class and sample weight
    opt = torch.optim.LBFGS([bag.weight, bias], lr=1, max_iter=epochs * 5, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = bag(flat_i, offsets, per_sample_weights=flat_v) + bias
        loss = -(weighted * torch.log_softmax(z, dim=1)).sum() / weighted.sum() + l2 * bag.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return bag.weight.detach().numpy(), bias.detach().numpy()


# ---------------------------------------------------------------------------------------
# The teacher (distillation): scripts/emotion_teacher.py scores sentences with an open LLM
# ---------------------------------------------------------------------------------------

TEACHER = Path("data/emotion_teacher")
TEACHER_WEIGHT, TEACHER_L2 = 1.0, 1e-5  # chosen on held-out splits: data/emotion_teacher/reader_distilled/select.log


def teacher_sentences(folder: Path = TEACHER, data: Path = FOLDER) -> list[tuple[str, list[float]]]:
    """New sentences written by the teacher in 30 everyday styles (chats, emails, reviews, phone
    calls…), where the reader was weakest, with its five probabilities as soft labels. Kept only
    when its own reading agrees with the emotion it was asked to write. Exam sentences and
    hand-labelled ones are left out.

    Not used: its labels on Common Voice and the novels. There it hears emotions in plain
    narration ("Il dramma passava dalle scuderie al palazzo" → sadness, sure at 100%) and agreed
    with only 64% of those neutral sentences."""
    path = folder / "written_scored.jsonl"
    if not path.exists():
        return []
    held = {_key(t) for ex in exams(data).values() for t, _ in ex} | {_key(t) for t, _ in training_sentences(data)}
    out, seen = [], set()
    for r in _jsonl(path):
        k = _key(r["text"])
        if CLASSES[int(np.argmax(r["p"]))] == r["asked"] and k not in held and k not in seen:
            seen.add(k)
            out.append((r["text"], r["p"]))
    return out


RECIPE = "aria.emotion_text: words, word pairs, 3-5-letter pieces; FNV-1a buckets; 1+log(count), L2 per half"


def save(w: np.ndarray, b: np.ndarray, half: int = HALF, weights: Path = WEIGHTS, meta_path: Path = META,
         recipe: str = RECIPE) -> None:
    """int8 weights, one scale per class (the largest weight of each class becomes ±127)."""
    scales = np.abs(w).max(axis=0) / 127
    scales[scales == 0] = 1
    q = np.clip(np.round(w / scales), -127, 127).astype(np.int8)
    q.tofile(weights)
    meta = {"half": half, "classes": CLASSES, "scales": scales.tolist(), "bias": b.tolist(),
            "recipe": recipe}
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def accuracy(model: TextEmotion, sentences: list[tuple[str, int]]) -> float:
    right = sum(max(p := model.probs(t), key=p.get) == CLASSES[y] for t, y in sentences)
    return right / max(1, len(sentences))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.emotion_text", description=__doc__.split("\n")[0])
    parser.add_argument("text", nargs="*", help="sentences to read (or: train, exam)")
    args = parser.parse_args()
    if args.text == ["train"]:
        data = training_sentences()
        counts = np.bincount([y for _, y in data], minlength=len(CLASSES))
        print(f"{len(data)} sentences: " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, counts)))
        taught = teacher_sentences()
        if taught:  # distillation: weight 1 and l2 1e-5, chosen on held-out splits (never on the exams)
            print(f"+ {len(taught)} sentences written and labelled by the teacher ({TEACHER})")
            save(*train(data + taught, l2=TEACHER_L2, sample_weights=[1.0] * len(data) + [TEACHER_WEIGHT] * len(taught)),
                 recipe=RECIPE + f"; + {len(taught)} teacher sentences (Qwen3-8B soft labels, weight {TEACHER_WEIGHT}, l2 {TEACHER_L2})")
        else:
            save(*train(data))
        default.cache_clear()
        print(f"saved {WEIGHTS} ({WEIGHTS.stat().st_size // 1024} KB) and {META.name}")
        args.text = ["exam"]
    if args.text == ["exam"]:
        model = default()
        for name, ex in exams().items():
            print(f"{name:6s} {accuracy(model, ex) * 100:5.1f}%  ({len(ex)} sentences never trained on)")
        return
    model = default()
    for t in args.text or []:
        p = model.probs(t)
        top = max(p, key=p.get)
        print(f"{top:8s} {p[top]:.2f}   " + "  ".join(f"{c} {v:.2f}" for c, v in p.items()) + f"   «{t}»")


if __name__ == "__main__":
    main()
