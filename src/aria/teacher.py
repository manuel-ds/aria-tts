"""The linguistic teacher: an Italian BERT that "describes" every word of the sentence.

    uv run --group data python -m aria.teacher --folder DATA

BERT has read a huge amount of Italian. For each word it produces a vector that sums up its
role in the whole sentence: whether it opens an aside, whether it is the important word,
whether a unit of meaning ends with it. These are the things that decide where to pause and
where to put emphasis.

Our encoder is small and has only read our dataset. During training we ask it, besides its own
job, to imitate these vectors (aria.train, the "teacher" loss); then BERT is thrown away and
the speaking model stays small.

Here we compute the vectors once, for every sentence of the dataset, and save them in
DATA/teacher/<id>.npy: one row per word, in the same order as the model's words.
Model: dbmdz/bert-base-italian-xxl-cased, MIT license.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TEACHER_MODEL = "dbmdz/bert-base-italian-xxl-cased"  # MIT license
SIZE = 768
LAYERS = 4  # mean of the last 4 layers: richer in syntax than the last one alone


def words(text: str) -> list[str]:
    """The words as our model sees them: one for each group of phonemes between two "|".
    Same split as aria.dataset.sequence (apostrophes join: "l'acqua" is one word)."""
    from aria.phonemes import PUNCTUATION, split_sentence
    from aria.normalize import normalize_text

    return [piece for piece in split_sentence(normalize_text(text)) if piece not in PUNCTUATION]


def word_groups(phonemes: list[str]) -> list[tuple[int, int]]:
    """Where each word sits in the phoneme sequence: (start, end). Words are the stretches
    between one special symbol and the next ("|" or punctuation)."""
    from aria.inventory import SPECIAL

    groups, start = [], None
    for i, f in enumerate([*phonemes, "|"]):
        special = f in SPECIAL
        if not special and start is None:
            start = i
        elif special and start is not None:
            groups.append((start, i))
            start = None
    return groups


class Teacher:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL)
        self.bert = AutoModel.from_pretrained(TEACHER_MODEL).to(self.device).eval()

    def vectors(self, sentences: list[list[str]]) -> list[np.ndarray]:
        """For each sentence (already split into words): a [words, 768] matrix.
        A word's vector is the mean of its pieces (BERT splits rare words)."""
        torch = self.torch
        encode = self.tokenizer(sentences, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True)
        with torch.inference_mode():
            output = self.bert(**{k: v.to(self.device) for k, v in encode.items()}, output_hidden_states=True)
        layers = torch.stack(output.hidden_states[-LAYERS:]).mean(0).float().cpu().numpy()  # [B, pieces, 768]
        results = []
        for b, sentence_words in enumerate(sentences):
            indices = encode.word_ids(b)
            v = np.zeros((len(sentence_words), SIZE), np.float32)
            for p in range(len(sentence_words)):
                pieces = [t for t, w in enumerate(indices) if w == p]
                if pieces:
                    v[p] = layers[b, pieces].mean(0)
            results.append(v)
        return results


def compute(folder: Path, batch: int = 32) -> None:
    from aria.dataset import read_manifest

    output = folder / "teacher"
    output.mkdir(exist_ok=True)
    manifest = [r for r in read_manifest(folder) if "discarded" not in r and "phonemes" in r]
    teacher = Teacher()
    done = skipped = 0
    for start in range(0, len(manifest), batch):
        block = manifest[start : start + batch]
        group = [r for r in block if not (output / f"{r['id']}.npy").exists()]
        group = [r for r in group if len(words(r["text"])) == len(word_groups(r["phonemes"]))]
        skipped += len(block) - len(group)
        if not group:
            continue
        for r, v in zip(group, teacher.vectors([words(r["text"]) for r in group])):
            np.save(output / f"{r['id']}.npy", v.astype(np.float16))
            done += 1
        if start % (batch * 50) == 0:
            print(f"   {start + len(group)}/{len(manifest)}", flush=True)
    print(f"teacher vectors: {done} new sentences in {output} (skipped {skipped}: already done or words not aligned)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.teacher", description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    compute(args.folder, args.batch)


if __name__ == "__main__":
    main()
