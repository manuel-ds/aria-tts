"""The dataset on Hugging Face: built once, then any GPU pod downloads it again in a few minutes.

    python -m aria.hub check    --repo USER/NAME                  # does the token work? is the repo private?
    python -m aria.hub upload   --repo USER/NAME --folder DATA    # pack and upload
    python -m aria.hub download --repo USER/NAME --folder DATA    # download and unpack

The token never sits in a file: huggingface_hub reads it from the HF_TOKEN environment variable
(on a Runpod pod it comes from a Runpod secret).

Why packs: the dataset is made of about 60,000 small files (audio, measurements, BERT vectors).
Uploading them one by one means 60,000 requests, and Hugging Face slows down whoever makes too
many. Instead they go into a few .tar archives of about 1 GB ("packs"): few large requests,
which travel at the full speed of the datacenter's connection.

Two parts:
  training   clip/, features/, teacher/ + manifest.jsonl and stats.json: what training needs
  raw        the original audio: only needed to rebuild the dataset from scratch,
             even if one day the source link stopped working
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import time
from pathlib import Path

REPO_TYPE = "dataset"
PARTS = {"training": ("clip", "features", "teacher"), "raw": ("raw",)}
SINGLE_FILES = ("manifest.jsonl", "stats.json")
PACK_SIZE = 1 << 30  # about 1 GB per archive
LICENSE = Path(__file__).parent / "resources" / "mailabs_license.txt"
# Hugging Face wants an https address for the license: the official M-AILABS page
LICENSE_PAGE = "https://github.com/imdatceleste/m-ailabs-dataset"


# ---------------------------------------------------------------------------------------
# Packing and unpacking (no network)
# ---------------------------------------------------------------------------------------


def _fingerprint(path: Path) -> str:
    """A file's sha256 fingerprint: if a single byte changes, all of it changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def pack_folders(
    folder: Path,
    staging: Path,
    parts=tuple(PARTS),
    size: int = PACK_SIZE,
) -> dict:
    """Puts the dataset's files into .tar archives of about `size` bytes, in staging/packs.
    Returns the contents (which packs, how many files, fingerprints) and saves them in
    staging/contents.json."""
    (staging / "packs").mkdir(parents=True, exist_ok=True)
    contents = {"created": time.strftime("%Y-%m-%d %H:%M"), "parts": {}}
    for part in parts:
        folders = [c for c in PARTS[part] if (folder / c).is_dir()]
        missing_items = sorted(set(PARTS[part]) - set(folders))
        if missing_items:
            print(f"   warning: part {part} is missing {', '.join(missing_items)}")
        files = sorted(
            p for c in folders for p in (folder / c).rglob("*") if p.is_file()
        )
        packs, archive, filled = [], None, 0
        for p in files:
            if archive is None or filled >= size:
                if archive is not None:
                    archive.close()
                name = f"packs/{part}-{len(packs):03d}.tar"
                archive, filled = tarfile.open(staging / name, "w"), 0
                packs.append({"name": name, "files": 0})
            archive.add(p, arcname=str(p.relative_to(folder)))
            filled += p.stat().st_size
            packs[-1]["files"] += 1
        if archive is not None:
            archive.close()
        for pack in packs:
            pack["bytes"] = (staging / pack["name"]).stat().st_size
            pack["sha256"] = _fingerprint(staging / pack["name"])
        contents["parts"][part] = {"folders": folders, "packs": packs}
        print(
            f"   {part}: {len(files)} files in {len(packs)} packs, {sum(p['bytes'] for p in packs) / 1e9:.2f} GB"
        )
    for name in SINGLE_FILES:
        if (folder / name).exists():
            shutil.copy(folder / name, staging / name)
    (staging / "contents.json").write_text(
        json.dumps(contents, indent=1), encoding="utf-8"
    )
    return contents


def unpack_folders(staging: Path, folder: Path, parts=("training",)) -> int:
    """Checks the fingerprints of the downloaded packs and extracts them into `folder`.
    Returns how many files."""
    contents = json.loads((staging / "contents.json").read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for part in parts:
        if part not in contents["parts"]:
            raise SystemExit(
                f"part {part} is not in the repository (there are: {', '.join(contents['parts'])})"
            )
        for pack in contents["parts"][part]["packs"]:
            path = staging / pack["name"]
            if _fingerprint(path) != pack["sha256"]:
                raise SystemExit(
                    f"{pack['name']} is damaged: the fingerprint does not match"
                )
            with tarfile.open(path) as archive:
                # filter="data": no absolute paths, odd links or special permissions
                archive.extractall(folder, filter="data")
            extracted += pack["files"]
    for name in SINGLE_FILES:
        if (staging / name).exists():
            shutil.copy(staging / name, folder / name)
    return extracted


def card(contents: dict) -> str:
    """The repository README ("dataset card"): where the data comes from and under which license."""
    rows = []
    for part, data in contents["parts"].items():
        gb = sum(p["bytes"] for p in data["packs"]) / 1e9
        files = sum(p["files"] for p in data["packs"])
        rows.append(
            f"| {part} | {', '.join(data['folders'])} | {files} | {len(data['packs'])} | {gb:.2f} GB |"
        )
    table = "\n".join(rows)
    return f"""---
license: other
license_name: m-ailabs
license_link: {LICENSE_PAGE}
language:
- it
pretty_name: Italian male voice from M-AILABS, prepared for a tiny TTS
---

# Italian male voice from M-AILABS, prepared for training

The voice of Riccardo Fasol (LibriVox audiobooks) from the M-AILABS dataset, ready for
training: audio trimmed and normalized at 16 kHz, phonemes, phoneme durations, pitch, voicing and
energy every 10 ms, and an Italian BERT vector for every word. Created on {contents["created"]}.

| part | folders | files | packs | size |
|---|---|---|---|---|
{table}

The files are inside `.tar` archives in `packs/`; `contents.json` says what is in each archive
and its sha256 fingerprint. `manifest.jsonl` has one row per clip (text, phonemes, durations, split).

## Provenance and license

- **Audio and transcriptions:** M-AILABS Speech Dataset, reader `riccardo_fasol`. The LibriVox
  recordings and the books are in the public domain. The M-AILABS license, which must be kept
  with the data, is in [LICENSE-M-AILABS.txt](LICENSE-M-AILABS.txt):
  Copyright (c) 2017-2019 by the original creators @ M-AILABS;
  Copyright (c) 2020 I. Celeste Aurora Solak.
- **Vectors in `teacher/`:** computed with `dbmdz/bert-base-italian-xxl-cased` (MIT license).
- **Phonemes, durations and measurements:** computed by us; the alignment uses
  `jonatasgrosman/wav2vec2-large-xlsr-53-italian` (Apache-2.0).
"""


# ---------------------------------------------------------------------------------------
# Hugging Face (network)
# ---------------------------------------------------------------------------------------


def can_write(who: dict, repo: str) -> bool | None:
    """From the whoami answer: can the token write to the repository? None = can't tell."""
    token = who.get("auth", {}).get("accessToken", {})
    role = token.get("role")
    if role in ("write", "admin"):
        return True
    if role == "read":
        return False
    if role == "fineGrained":
        permissions = token.get("fineGrained", {})
        entries = permissions.get("scoped", []) + [
            {"entity": {"name": repo}, "permissions": permissions.get("global", [])}
        ]
        owner = repo.split("/")[0]
        return any("repo.write" in v.get("permissions", []) and v.get("entity", {}).get("name") in (repo, owner)
                   for v in entries)  # fmt: skip
    return None


def check(repo: str, api=None, writing: bool = True) -> None:
    """Before anything else: the token works, can write, the repository exists and is PRIVATE."""
    from huggingface_hub.errors import RepositoryNotFoundError

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        who = api.whoami()
    except Exception as error:  # token missing, expired or wrong
        raise SystemExit(
            f"the token does not work ({type(error).__name__}): is HF_TOKEN in the environment?"
        ) from error
    print(
        f"valid token · user {who.get('name')} · token type {who.get('auth', {}).get('accessToken', {}).get('role')}"
    )
    if writing:
        permission = can_write(who, repo)
        if permission is False:
            raise SystemExit(f"the token is not allowed to write to {repo}")
        print(
            "write permission: "
            + (
                "yes"
                if permission
                else "can't tell from the token, we'll find out when uploading"
            )
        )
    try:
        info = api.repo_info(repo, repo_type=REPO_TYPE)
    except RepositoryNotFoundError as error:
        try:
            api.repo_info(repo, repo_type="model")
            where = "exists as a MODEL repository, not a dataset: create it as a dataset"
        except RepositoryNotFoundError:
            where = "does not exist, or the token can't see it"
        raise SystemExit(f"the dataset {repo} {where}") from error
    if not info.private:
        raise SystemExit(
            f"the dataset {repo} is PUBLIC: nothing will be uploaded until it is private"
        )
    print(f"dataset {repo}: exists and is private")


def synthetic_card(contents: dict) -> str:
    """The card of the synthetic dataset (version 3): Qwen3-TTS's voice 6."""
    rows = []
    for part, data in contents["parts"].items():
        gb = sum(p["bytes"] for p in data["packs"]) / 1e9
        files = sum(p["files"] for p in data["packs"])
        rows.append(
            f"| {part} | {', '.join(data['folders'])} | {files} | {len(data['packs'])} | {gb:.2f} GB |"
        )
    table = "\n".join(rows)
    return f"""# Synthetic Italian female voice ("voice 6"), prepared for a tiny TTS

Italian sentences read by a voice designed with Qwen3-TTS VoiceDesign and cloned with the Base
model (Qwen/Qwen3-TTS-12Hz-1.7B, Apache-2.0 license), at 24 kHz. Every sentence was checked with
Whisper-small and regenerated if misread. Created on {contents["created"]}.

| part | folders | files | packs | size |
|---|---|---|---|---|
{table}

Same layout as the M-AILABS dataset at the repository root: `.tar` archives in `packs/`,
`contents.json` with the sha256 fingerprints, `manifest.jsonl` with text, phonemes and durations.
`voice/` holds the voice's fingerprint (reference audio, description, reference text).

## Provenance and license

- **Audio:** generated with Qwen3-TTS (Apache-2.0).
- **Texts:** Mozilla Common Voice (sentences donated by volunteers, CC0); transcriptions of the
  LibriVox novels from the M-AILABS dataset (public domain; M-AILABS copyright notice in
  [LICENSE-M-AILABS.txt](LICENSE-M-AILABS.txt)); sentences built from templates (numbers, dates, prices).
- **Vectors in `teacher/`:** `dbmdz/bert-base-italian-xxl-cased` (MIT).
- **Phonemes, durations and measurements:** computed by us; alignment with
  `jonatasgrosman/wav2vec2-large-xlsr-53-italian` (Apache-2.0).
"""


def upload(
    repo: str,
    folder: Path,
    staging: Path,
    parts=tuple(PARTS),
    api=None,
    reuse: bool = False,
    prefix: str = "",
    voice: Path | None = None,
) -> None:
    """Packs and uploads. With reuse=True and the packs already in `staging` (a previous attempt
    that failed after packing) they are not rebuilt: that saves quite a few minutes.
    `prefix`: the repository subfolder (e.g. "voce6"), so several datasets can live together.
    `voice`: the folder with the synthetic voice's fingerprint, saved along with the data."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    check(repo, api)
    if staging.resolve() in (folder.resolve(), *folder.resolve().parents):
        raise SystemExit(
            f"the staging folder {staging} contains the dataset: it would be deleted"
        )
    if reuse and (staging / "contents.json").exists():
        contents = json.loads(
            (staging / "contents.json").read_text(encoding="utf-8")
        )
        print(f"=== reusing the packs of {contents['created']} in {staging}")
    else:
        if staging.exists():
            shutil.rmtree(
                staging
            )  # new packs: no leftovers from a previous attempt
        print("=== packing")
        contents = pack_folders(folder, staging, parts)
    synthetic = (
        folder / "raw" / "check_log.jsonl"
    ).exists()  # written by aria.synthetic
    (staging / "README.md").write_text(
        (synthetic_card if synthetic else card)(contents), encoding="utf-8"
    )
    shutil.copy(LICENSE, staging / "LICENSE-M-AILABS.txt")
    if voice is not None:
        shutil.copytree(voice, staging / "voice", dirs_exist_ok=True)
    print("=== uploading" + (f" to {prefix}/" if prefix else ""))
    api.upload_folder(repo_id=repo, repo_type=REPO_TYPE, folder_path=staging, path_in_repo=prefix or None,
                      commit_message=f"dataset of {contents['created']}" + (f" ({prefix})" if prefix else ""))  # fmt: skip
    # check: read the list of files back from the repository
    in_repo = set(api.list_repo_files(repo, repo_type=REPO_TYPE))
    expected_all = {
        (f"{prefix}/" if prefix else "") + p.relative_to(staging).as_posix()
        for p in staging.rglob("*")
        if p.is_file()
    }
    missing = sorted(expected_all - in_repo)
    if missing:
        raise SystemExit(
            f"after the upload {len(missing)} files are missing, e.g. {missing[:3]}"
        )
    print(f"uploaded {len(expected_all)} files to {repo}: verified")
    shutil.rmtree(staging)


def download(
    repo: str, folder: Path, parts=("training",), prefix: str = ""
) -> None:
    from huggingface_hub import snapshot_download

    from aria import legacy

    check(repo, writing=False)
    staging = folder / ".downloaded"
    schemas = ["contents.json", *SINGLE_FILES, *[f"packs/{p}-*.tar" for p in parts]]
    # datasets uploaded by the first, Italian-named versions of the code
    old_parts = {v: k for k, v in legacy.PARTS.items()}
    schemas += ["contenuto.json", "elenco.jsonl", "statistiche.json", *[f"pacchi/{old_parts[p]}-*.tar" for p in parts]]
    schemas = [f"{prefix}/{s}" for s in schemas] if prefix else schemas
    start = time.time()
    snapshot_download(
        repo, repo_type=REPO_TYPE, local_dir=staging, allow_patterns=schemas, max_workers=8
    )
    print(f"downloaded in {time.time() - start:.0f} s")
    root = staging / prefix if prefix else staging
    if (root / "contenuto.json").exists() and not (root / "contents.json").exists():
        legacy.migrate_dataset(root)  # contenuto.json → contents.json, elenco.jsonl → manifest.jsonl...
    extracted = unpack_folders(root, folder, parts)
    shutil.rmtree(staging)
    legacy.migrate_dataset(folder)  # old packs contain misure/ and insegnante/: features/ and teacher/
    print(f"{extracted} files extracted into {folder} ({', '.join(parts)})")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m aria.hub", description=__doc__.split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "upload", "download"):
        p = sub.add_parser(name)
        p.add_argument(
            "--repo", required=True, help="the dataset on Hugging Face, USER/NAME"
        )
        if name != "check":
            p.add_argument("--folder", type=Path, required=True)
            p.add_argument(
                "--prefix",
                default="",
                help="repository subfolder (e.g. voce6)",
            )
            p.add_argument("--parts", nargs="+", choices=list(PARTS),
                           default=list(PARTS) if name == "upload" else ["training"])  # fmt: skip
        if name == "upload":
            p.add_argument("--staging", type=Path, default=Path("/root/packs"),
                           help="where to build the packs before uploading (a local disk is best)")  # fmt: skip
            p.add_argument(
                "--reuse-packs",
                action="store_true",
                help="if the packs are already in --staging, don't rebuild them",
            )
            p.add_argument(
                "--voice",
                type=Path,
                help="the synthetic voice's fingerprint to save (e.g. data/qwen_voice)",
            )
    args = parser.parse_args()
    if args.command == "check":
        check(args.repo)
    elif args.command == "upload":
        upload(args.repo, args.folder, args.staging, args.parts, reuse=args.reuse_packs,
               prefix=args.prefix, voice=args.voice)  # fmt: skip
    else:
        download(args.repo, args.folder, args.parts, args.prefix)


if __name__ == "__main__":
    main()
