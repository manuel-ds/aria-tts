"""Emotions: Aria understands what it says and can act on demand.

Four orthogonal continuous emotion axes in [0, 1]^4:
  - joy     (gioia)
  - anger   (rabbia)
  - sadness (tristezza)
  - fear    (paura)
Neutral is the origin (0, 0, 0, 0). Any emotion can be chosen by name ("rabbia"), blended
("paura:0.7,tristezza:0.4"), given as 4 numbers, or guessed from the text ("auto").

Dataset pipeline (two-stage VoiceDesign -> ChatterboxVC to keep voice 6's identity):
    uv run python -m aria.emotion sentences-v2 --output data/synthetic/emotions_v2.jsonl
    # on the GPU pod: scripts/pod_v4.sh (VoiceDesign -> ChatterboxVC -> Whisper + emotion2vec+)
    python -m aria.dataset all --folder EMO --source synthetic --emotion-loudness
    python -m aria.emotion label --folder EMO
    python -m aria.emotion merge --neutral DATA --emotional EMO --output BOTH
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

AXES = ("joy", "anger", "sadness", "fear")
SIZE = len(AXES)
EMOTIONS = {
    "neutral": (0.0, 0.0, 0.0, 0.0),
    "joy": (1.0, 0.0, 0.0, 0.0),
    "anger": (0.0, 1.0, 0.0, 0.0),
    "sadness": (0.0, 0.0, 1.0, 0.0),
    "fear": (0.0, 0.0, 0.0, 1.0),
}
ITALIAN = {
    "neutro": "neutral",
    "neutra": "neutral",
    "gioia": "joy",
    "felice": "joy",
    "rabbia": "anger",
    "arrabbiata": "anger",
    "tristezza": "sadness",
    "triste": "sadness",
    "paura": "fear",
    "spaventata": "fear",
}
EMOTION_CLASSES = ("neutral", *AXES)  # index 0 = neutral, 1..4 = AXES

# Consistent target loudness per emotion (dB RMS on speech frames; neutral matches aria.dataset -20 dB).
# Preserves natural dynamic contrast (anger louder, sadness softer) without Qwen's random gain noise.
TARGET_RMS_DB = {
    "neutral": -20.0,
    "joy": -18.8,
    "anger": -17.8,
    "sadness": -22.8,
    "fear": -20.5,
}

# Calibrated Qwen3-TTS VoiceDesign prompts (adult Italian female register, before ChatterboxVC -> voice 6).
VOICEDESIGN_PROMPTS = {
    "neutral": (
        "A gentle, warm adult Italian female voice, natural and clear, speaking smoothly at a relaxed pace, "
        "like a native speaker."
    ),
    "joy": (
        "A warm, natural adult Italian female voice speaking with genuine happiness, bright smile and lively "
        "enthusiasm, expressive upbeat melody, natural adult pitch, not shrill or childish."
    ),
    "anger": (
        "A natural adult Italian female voice speaking with firm, controlled, intense anger. "
        "Medium-low tense voice, forceful, sharp articulation and strong emphasis, serious, not screaming or shrill."
    ),
    "sadness": (
        "A natural adult Italian female voice speaking with deep sadness and grief. "
        "Soft, quiet, heavy, slightly fragile and tired voice, noticeably slow pace with pauses and falling endings."
    ),
    "fear": (
        "A natural adult Italian female voice speaking with genuine fear and anxiety. "
        "Tense, shaky, slightly breathy and trembling voice, startled and nervous, not merely rushed."
    ),
}

# Short versatile Italian sentences that genuinely make sense in ALL four emotions (for paired decoupling).
AMBIGUOUS_SENTENCES = [
    "Non ci posso credere.",
    "È arrivato proprio adesso.",
    "Sapevo che sarebbe successo.",
    "Devi venire subito qui.",
    "Guarda cos'hanno fatto.",
    "Non me l'aspettavo proprio.",
    "È tutto finito.",
    "Non riesco a dirlo.",
    "Hanno appena chiamato.",
    "Aspetta un secondo, ascoltami.",
    "Non può essere vero.",
    "Sta succedendo di nuovo.",
    "Hai visto cosa c'è là fuori?",
    "Non doveva andare così.",
    "Dimmi che stai scherzando.",
    "Finalmente sei arrivato.",
    "Non mi risponde nessuno.",
    "L'ho appena scoperto.",
    "Questa cosa cambia tutto.",
    "Non so cosa pensare.",
    "Lascia stare, ci penso io.",
    "Ma davvero l'hai fatto tu?",
    "Qualcuno ha bussato alla porta.",
    "Non voglio più parlarne.",
    "Hanno preso una decisione.",
    "Devi vederlo con i tuoi occhi.",
    "Non è rimasto più niente.",
    "Mi hanno cercata tutto il giorno.",
    "Adesso basta, fermati.",
    "Non ho parole.",
    "È successo tutto all'improvviso.",
    "Dobbiamo andarcene subito.",
    "Non riesco a crederci ancora.",
    "Mi sono ricordata solo adesso.",
    "Ecco chi era al telefono.",
    "Non dovevi fare questo.",
    "Siamo arrivati troppo tardi.",
    "C'è una lettera per te.",
    "Nessuno mi aveva avvisata.",
    "Sta per iniziare adesso.",
    "Non lo dimenticherò mai.",
    "È proprio quello che temevo.",
    "Vieni a vedere cosa c'è qui.",
    "Non puoi restare qui da solo.",
    "Ho sentito tutto quello che hai detto.",
    "Stanno arrivando anche gli altri.",
    "Non c'è più tempo.",
    "Era lì davanti a noi.",
    "Non avrei mai pensato a una cosa simile.",
    "Si è aperta la porta.",
    "Tutto è cambiato in un attimo.",
    "Non ti avevo riconosciuto.",
    "Hanno spento tutte le luci.",
    "Devi ascoltarmi fino in fondo.",
    "Questa volta è diverso.",
    "Mi tremano ancora le mani.",
    "Non so se ce la faremo.",
    "Qualcosa non torna in questa storia.",
    "Guarda chi c'è dietro di te.",
    "Non volevo che finisse così.",
    "È esattamente quello che aspettavo.",
    "L'hanno detto proprio adesso.",
    "Non puoi andartene così.",
    "C'è un messaggio nuovo per te.",
    "Ho capito tutto solo ora.",
    "Non dovevamo venire qui.",
    "Stavano aspettando solo noi.",
    "Non è ancora finita.",
    "Dimmi la verità adesso.",
    "È sparito nel nulla.",
    "Non posso lasciarti andare.",
    "Hanno cambiato tutti i piani.",
    "Avevi ragione tu fin dall'inizio.",
    "Non riesco a fermarmi.",
    "Senti questo rumore?",
    "Dobbiamo parlare subito.",
    "Non è quello che avevo chiesto.",
    "Finalmente è arrivato il momento.",
    "Non c'era nessuno quando sono arrivata.",
    "Ricordati bene quello che ti ho detto.",
]

FOLDER = Path("data/synthetic")
N_VALIDATION = 100


def vector(emotion: str | tuple | list | None) -> tuple[float, ...] | None:
    """An emotion as 4 numbers (joy, anger, sadness, fear) in [0, 1]^4:
    accepts a name ("joy" or Italian "gioia"), a blend ("paura:0.7,tristezza:0.4"),
    4 comma-separated numbers, a tuple/list, or None (= auto from text)."""
    if emotion is None or isinstance(emotion, (tuple, list)):
        return None if emotion is None else tuple(float(v) for v in emotion)
    text = emotion.strip().lower()
    name = ITALIAN.get(text, text)
    if name in EMOTIONS:
        return EMOTIONS[name]
    if ":" in text:
        out = [0.0] * SIZE
        for part in text.split(","):
            k, sep, val = part.partition(":")
            if not sep:
                raise ValueError(f"invalid emotion blend part: {part!r}")
            ename = ITALIAN.get(k.strip(), k.strip())
            if ename not in AXES:
                raise ValueError(f"unknown emotion axis {k.strip()!r} (choose from {', '.join(AXES)})")
            out[AXES.index(ename)] = float(val.strip())
        return tuple(out)
    values = [float(v) for v in text.split(",")]
    if len(values) != SIZE:
        raise ValueError(f"an emotion is a name ({', '.join(EMOTIONS)}) or {SIZE} numbers: {emotion!r}")
    return tuple(values)


def nearest(values) -> str:
    """The name of the emotion closest to these numbers (neutral if weak)."""
    vals = tuple(float(v) for v in values)
    if len(vals) == SIZE:
        peak = max(vals)
        if peak < 0.35:
            return "neutral"
        return AXES[vals.index(peak)]
    # Legacy 3-dim PAD fallback
    pad = {
        "neutral": (0.0, 0.0, 0.0),
        "joy": (0.8, 0.5, 0.4),
        "sadness": (-0.6, -0.4, -0.4),
        "anger": (-0.6, 0.8, 0.6),
        "fear": (-0.6, 0.6, -0.6),
        "calm": (0.5, -0.6, 0.2),
    }
    return min(pad, key=lambda k: sum((a - b) ** 2 for a, b in zip(pad[k], vals)))


def class_index(name: str) -> int:
    """Class index for emotion_head cross-entropy: 0 = neutral, 1..4 = AXES."""
    canonical = ITALIAN.get(name.strip().lower(), name.strip().lower())
    return EMOTION_CLASSES.index(canonical)


# ---------------------------------------------------------------------------------------
# 1. Sentence lists (on the Mac)
# ---------------------------------------------------------------------------------------


def sentences_v2(
    folder: Path = FOLDER,
    takes_per_emotional: int = 2,
    neutral_vc_anchor: int = 350,
    seed: int = 0,
) -> list[dict]:
    """Builds the clean v2 emotion sentence list for VoiceDesign -> ChatterboxVC:
      - all sentences in folder/emotions/{gioia,rabbia,tristezza,paura}.txt (takes_per_emotional times,
        different seeds), excluding held-out test.jsonl and exam sentences;
      - all versatile AMBIGUOUS_SENTENCES spoken in EVERY emotion (origin="decoupled");
      - `neutral_vc_anchor` neutral Common Voice sentences passed through VoiceDesign(neutral) ->
        ChatterboxVC (origin="neutral_vc") so the model never equates VC acoustics with emotion.
    """
    from aria.exam import comparable, modern_sentences, test_sentences
    from aria.normalize import normalize_text
    from aria.synthetic import read_jsonl

    rng = random.Random(seed)
    held_out = {comparable(r["text"]) for r in read_jsonl(folder / "emotions" / "test.jsonl")}
    held_out |= {comparable(f["text"]) for f in modern_sentences() + test_sentences()}

    rows: list[dict] = []
    it_for = {"joy": "gioia", "anger": "rabbia", "sadness": "tristezza", "fear": "paura"}
    for emo in AXES:
        lines = [x.strip() for x in (folder / "emotions" / f"{it_for[emo]}.txt").read_text(encoding="utf-8").splitlines()]
        for text in (x for x in lines if x and comparable(x) not in held_out):
            spoken = normalize_text(text)
            for take in range(takes_per_emotional):
                rows.append({"origin": "emotion", "emotion": emo, "take": take, "text": text, "spoken": spoken})

    for text in AMBIGUOUS_SENTENCES:
        if comparable(text) in held_out:
            continue
        spoken = normalize_text(text)
        for emo in AXES:
            rows.append({"origin": "decoupled", "emotion": emo, "take": 0, "text": text, "spoken": spoken})

    cv_path = folder / "sentences.jsonl"
    if neutral_vc_anchor > 0 and cv_path.exists():
        neutral = [
            r for r in read_jsonl(cv_path)
            if r["origin"] == "cv" and 4 <= len(r["text"].split()) <= 14 and comparable(r["text"]) not in held_out
        ]
        for r in rng.sample(neutral, min(neutral_vc_anchor, len(neutral))):
            rows.append({"origin": "neutral_vc", "emotion": "neutral", "take": 0, "text": r["text"], "spoken": r["spoken"]})

    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"v2e{i:05d}"
    return rows


# ---------------------------------------------------------------------------------------
# 2. Labels and merge (on the pod, after aria.dataset)
# ---------------------------------------------------------------------------------------


def label(folder: Path, n_validation: int = N_VALIDATION, seed: int = 0) -> None:
    """Writes each clip's emotion and origin into the manifest (from raw/check_log.jsonl) and
    creates the train/validation split (keeping only the active emotions + neutral)."""
    from aria.dataset import read_manifest, write_manifest
    from aria.synthetic import read_jsonl

    log = {r["id"]: r for r in read_jsonl(folder / "raw" / "check_log.jsonl")}
    rows = read_manifest(folder)
    for r in rows:
        info = log[r["id"]]
        r["emotion"] = info["emotion"]
        r["origin"] = info["origin"]
        if "ser_score" in info:
            r["ser_score"] = info["ser_score"]
        if r["emotion"] not in EMOTIONS and "discarded" not in r:
            r["discarded"] = f"unused emotion {r['emotion']}"
    good = sorted(r["id"] for r in rows if "discarded" not in r)
    random.Random(seed).shuffle(good)
    validation = set(good[:n_validation])
    for r in rows:
        if "discarded" not in r:
            r["split"] = "validation" if r["id"] in validation else "train"
    write_manifest(folder, rows)
    counts = {}
    for r in rows:
        if "discarded" not in r:
            counts[r["emotion"], r["split"]] = counts.get((r["emotion"], r["split"]), 0) + 1
    print("labelled:", ", ".join(f"{e} {s} {n}" for (e, s), n in sorted(counts.items())))


def merge(neutral: Path, emotional: Path, output: Path) -> None:
    """One dataset with both: the manifests one after the other (the neutral clips get the
    "neutral" emotion), the files symlinked. stats.json comes from the neutral one."""
    from aria.dataset import read_manifest, write_manifest

    output.mkdir(parents=True, exist_ok=True)
    rows = [r | {"emotion": r.get("emotion", "neutral")} for r in read_manifest(neutral)] + read_manifest(emotional)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "the two datasets share clip names"
    for sub in ("clip", "features", "teacher"):
        (output / sub).mkdir(exist_ok=True)
        for source in (neutral, emotional):
            if (source / sub).exists():
                for f in (source / sub).glob("*"):
                    target = output / sub / f.name
                    if not target.exists():
                        os.symlink(f.resolve(), target)
    for name in ("stats.json", "dataset_stats.json"):
        if (neutral / name).exists():
            (output / name).write_text((neutral / name).read_text(encoding="utf-8"), encoding="utf-8")
    write_manifest(output, rows)
    print(f"merged: {len(rows)} clips ({sum(r['emotion'] != 'neutral' for r in rows)} emotional) in {output}")


def main() -> None:
    from aria.synthetic import write_sentences

    parser = argparse.ArgumentParser(prog="python -m aria.emotion", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sentences", help="build the v2 sentence list (4 emotions + ambiguous paired + neutral VC anchor)")
    p.add_argument("--output", type=Path, default=FOLDER / "emotions_v2.jsonl")
    p.add_argument("--takes", type=int, default=2, help="takes per emotional sentence")
    p.add_argument("--neutral-anchor", type=int, default=350, help="neutral sentences passed through VC")
    p = sub.add_parser("label", help="emotions into the manifest of a generated dataset")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--validation", type=int, default=N_VALIDATION, help="clips kept for validation")
    p = sub.add_parser("merge", help="a neutral and an emotional dataset together")
    p.add_argument("--neutral", type=Path, required=True)
    p.add_argument("--emotional", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sentences":
        rows = sentences_v2(takes_per_emotional=args.takes, neutral_vc_anchor=args.neutral_anchor)
        write_sentences(rows, args.output)
        counts = {}
        for r in rows:
            counts[r["emotion"], r["origin"]] = counts.get((r["emotion"], r["origin"]), 0) + 1
        print(f"{len(rows)} sentences in {args.output}:", ", ".join(f"{e}/{o} {n}" for (e, o), n in sorted(counts.items())))
    elif args.command == "label":
        label(args.folder, args.validation)
    else:
        merge(args.neutral, args.emotional, args.output)


if __name__ == "__main__":
    main()
