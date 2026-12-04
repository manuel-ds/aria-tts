"""Reading files written by the first versions of the code, which used Italian names.

Models, training runs and datasets made before the code was translated to English have Italian
names inside them ("configurazione", "emb_simbolo", "elenco.jsonl", "misure/"...). This module
converts them:

  - model checkpoints are converted on the fly when loaded (aria.train.load);
  - datasets downloaded from an old Hugging Face upload are converted after unpacking (aria.hub);
  - local folders (datasets, training runs, exam results) are converted once with

        uv run python -m aria.legacy FOLDER [FOLDER ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CHECKPOINT = {
    "modello": "model", "ottimizzatore": "optimizer", "passo": "step", "configurazione": "config",
    "critici": "critics", "ottimizzatore_critici": "critics_optimizer",
}  # fmt: skip
CONFIG = {
    "larghezza": "width", "teste": "heads", "blocchi_testo": "text_blocks", "blocchi_a": "blocks_a",
    "blocchi_b": "blocks_b", "nascosto": "hidden", "log_f0_media": "log_f0_mean", "log_f0_dev": "log_f0_std",
    "energia_media": "energy_mean", "energia_dev": "energy_std", "fruscio_libero": "free_noise", "clic": "click",
    "pause_si_no": "pause_yes_no", "insegnante": "teacher", "melodia_generativa": "generative_melody",
    "cep_medio": "cep_mean",
}  # fmt: skip
WEIGHTS = {
    "blocchi": "blocks", "durate": "durations", "emb_accento": "emb_stress", "emb_lungo": "emb_long",
    "emb_simbolo": "emb_symbol", "ingresso": "input_proj", "ingresso_prosodia": "prosody_input", "norma": "norm",
    "norma_att": "norm_att", "norma_ff": "norm_ff", "norme": "norms", "pittore": "painter",
    "proiezione": "projection", "strati": "layers", "testa_prosodia": "prosody_head",
    "testa_sagome": "envelope_head", "tutti": "members", "uscita": "output", "uscita_pausa": "pause_output",
    "verso_insegnante": "to_teacher",
}  # fmt: skip
MANIFEST = {
    "testo": "text", "secondi": "seconds", "fonemi": "phonemes", "sentita": "heard", "fiducia": "confidence",
    "durate": "durations", "scartata": "discarded",
}  # fmt: skip
SPLITS = {"validazione": "validation"}
FEATURES = {"sonoro": "voiced", "energia": "energy"}
METRICS = {
    "passo": "step", "totale": "total", "durate": "durations", "sonoro": "voiced", "energia": "energy",
    "suono": "sound", "pause": "pauses", "melodia": "melody", "insegnante": "teacher",
    "estensione": "pitch_range", "estensione_pittore": "painter_pitch_range", "critici": "critics",
    "avversaria": "adversarial", "imitazione": "imitation", "rifinitura": "refinement",
}  # fmt: skip
CHECK_LOG = {
    "origine": "origin", "sentita": "heard", "tentativi": "attempts", "scelta": "choice", "tenuta": "kept",
    "letto": "spoken", "testo": "text",
}  # fmt: skip
ORIGINS = {"libro": "book", "modello": "template"}
CONTENTS = {
    "creato": "created", "parti": "parts", "cartelle": "folders", "pacchi": "packs", "nome": "name",
    "file": "files", "byte": "bytes",
}  # fmt: skip
PARTS = {"addestramento": "training", "grezzi": "raw"}
FOLDERS = {
    "misure": "features", "insegnante": "teacher", "grezzi": "raw", "campioni": "samples", "grafici": "plots",
    "moderne": "modern",
}  # fmt: skip
FILES = {
    "elenco.jsonl": "manifest.jsonl", "statistiche.json": "stats.json", "storia.json": "history.json",
    "validazione.json": "validation.json", "statistiche_dataset.json": "dataset_stats.json",
    "contenuto.json": "contents.json", "testi.txt": "texts.txt", "modello.txt": "model.txt",
    "misure.json": "measurements.json", "controllo.jsonl": "check_log.jsonl", "frasi.jsonl": "sentences.jsonl",
    "perdite.png": "losses.png", "melodia.png": "melody.png", "comprensibilita.png": "intelligibility.png",
    "domande.md": "questions.md", "chiave.json": "key.json",
}  # fmt: skip


def _keys(d: dict, mapping: dict) -> dict:
    return {mapping.get(k, k): v for k, v in d.items()}


# ---------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------


def convert_checkpoint(ckpt: dict) -> dict:
    """An old checkpoint ({"modello", "configurazione", ...}) with English names; a new one as it is."""
    if "configurazione" not in ckpt and "modello" not in ckpt:
        return ckpt
    new = _keys(ckpt, CHECKPOINT)
    if "config" in new:
        new["config"] = _keys(new["config"], CONFIG)
    for key in ("model", "critics"):
        if key in new:
            new[key] = {".".join(WEIGHTS.get(p, p) for p in k.split(".")): v for k, v in new[key].items()}
    return new


def convert_contents(contents: dict) -> dict:
    """An old contents.json (contenuto.json) with English keys. Pack file names stay as they are:
    they are the names of the files in the repository."""
    if "parti" not in contents:
        return contents
    new = _keys(contents, CONTENTS)
    new["parts"] = {
        PARTS.get(part, part): {
            "folders": [FOLDERS.get(c, c) for c in data["cartelle"]],
            "packs": [_keys(p, CONTENTS) for p in data["pacchi"]],
        }
        for part, data in contents["parti"].items()
    }
    return new


# ---------------------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------------------


def _rename(folder: Path) -> None:
    """Old file and folder names → new ones (only where the new one doesn't exist yet)."""
    for old, new in {**FOLDERS, **FILES}.items():
        if (folder / old).exists() and not (folder / new).exists():
            (folder / old).rename(folder / new)


def _rewrite_jsonl(path: Path, convert) -> None:
    if path.exists():
        rows = [convert(json.loads(r)) for r in path.read_text(encoding="utf-8").splitlines() if r.strip()]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def migrate_dataset(folder: Path) -> None:
    """A dataset folder (manifest, clip/, features/, teacher/, raw/) with English names."""
    import numpy as np

    _rename(folder)
    if (folder / "raw").is_dir():
        _rename(folder / "raw")

    def row(r):
        r = _keys(r, MANIFEST)
        if "split" in r:
            r["split"] = SPLITS.get(r["split"], r["split"])
        return r

    _rewrite_jsonl(folder / "manifest.jsonl", row)
    _rewrite_jsonl(folder / "raw" / "check_log.jsonl", lambda r: _keys(r, CHECK_LOG))
    stats = folder / "stats.json"
    if stats.exists():
        stats.write_text(json.dumps(_keys(json.loads(stats.read_text()), CONFIG)), encoding="utf-8")
    contents = folder / "contents.json"
    if contents.exists():
        contents.write_text(json.dumps(convert_contents(json.loads(contents.read_text())), indent=1), encoding="utf-8")
    features = sorted((folder / "features").glob("*.npz")) if (folder / "features").is_dir() else []
    if features and "sonoro" in np.load(features[0]).files:
        for f in features:
            d = np.load(f)
            np.savez_compressed(f, **{FEATURES.get(k, k): d[k] for k in d.files})


def migrate_sentences(path: Path) -> None:
    """The sentence list of the synthetic dataset (frasi.jsonl → sentences.jsonl)."""

    def row(r):
        r = _keys(r, CHECK_LOG)
        r["origin"] = ORIGINS.get(r.get("origin"), r.get("origin"))
        return r

    _rewrite_jsonl(path, row)


def migrate_run(folder: Path) -> None:
    """A training run (history, validation, checkpoints, samples) with English names."""
    import torch

    _rename(folder)
    for name in ("history.json", "validation.json"):
        if (folder / name).exists():
            rows = json.loads((folder / name).read_text())
            (folder / name).write_text(json.dumps([_keys(r, METRICS) for r in rows]))
    for old in [*folder.glob("passo_*.pt"), folder / "modello.pt", folder / "ultimo.pt"]:
        if old.exists():
            new_name = {"modello.pt": "model.pt", "ultimo.pt": "last.pt"}.get(old.name, old.name.replace("passo_", "step_"))
            torch.save(convert_checkpoint(torch.load(old, map_location="cpu", weights_only=False)), folder / new_name)
            old.unlink()
    if (folder / "samples").is_dir():
        for step in (folder / "samples").glob("passo_*"):
            _rename(step)
            step.rename(step.with_name(step.name.replace("passo_", "step_")))
    if (folder / "plots").is_dir():
        _rename(folder / "plots")


def migrate_exam(folder: Path) -> None:
    """An exam result (aria.exam) with English names: judgements, measurements, modern sentences."""
    _rename(folder)
    for old in folder.glob("giudizi_*.json"):
        judgements = json.loads(old.read_text(encoding="utf-8"))
        new = {k.replace("moderna_", "modern_"): _keys(v, {"sentito": "heard"}) for k, v in judgements.items()}
        old.with_name(old.name.replace("giudizi_", "judgements_")).write_text(
            json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        old.unlink()
    for wav in (folder / "modern").glob("moderna_*.wav") if (folder / "modern").is_dir() else []:
        wav.rename(wav.with_name(wav.name.replace("moderna_", "modern_")))


def migrate(folder: Path) -> str:
    """Recognizes what kind of folder it is and converts it. Returns the kind."""
    names = {p.name for p in folder.iterdir()}
    if names & {"elenco.jsonl", "manifest.jsonl"}:
        migrate_dataset(folder)
        return "dataset"
    if names & {"storia.json", "history.json", "modello.pt", "model.pt", "ultimo.pt", "last.pt"}:
        migrate_run(folder)
        return "run"
    if any(n.startswith(("giudizi_", "judgements_")) for n in names) or names & {"misure.json", "measurements.json"}:
        migrate_exam(folder)
        return "exam"
    if "frasi.jsonl" in names and "sentences.jsonl" not in names:
        (folder / "frasi.jsonl").rename(folder / "sentences.jsonl")
        names.add("sentences.jsonl")
    if "sentences.jsonl" in names:
        migrate_sentences(folder / "sentences.jsonl")
        return "sentences"
    return "nothing to do"


def main() -> None:
    folders = [Path(p) for p in sys.argv[1:]]
    if not folders:
        print(__doc__)
        return
    for folder in folders:
        print(f"{folder}: {migrate(folder)}")


if __name__ == "__main__":
    main()
