import json

import numpy as np
import pytest

from aria import hub


def fake_dataset(folder, clip=12):
    rng = np.random.default_rng(0)
    for i in range(clip):
        for sub, extension in (
            ("clip", "wav"),
            ("features", "npz"),
            ("teacher", "npy"),
        ):
            (folder / sub).mkdir(parents=True, exist_ok=True)
            (folder / sub / f"c{i:03d}.{extension}").write_bytes(
                rng.bytes(int(rng.integers(500, 3000)))
            )
    (folder / "raw" / "wavs").mkdir(parents=True)
    (folder / "raw" / "wavs" / "original.wav").write_bytes(rng.bytes(4000))
    (folder / "raw" / "metadata.csv").write_text("original|Una frase.\n")
    (folder / "manifest.jsonl").write_text(json.dumps({"id": "c000"}) + "\n")
    (folder / "stats.json").write_text("{}")
    (folder / "mailabs").mkdir()  # the other M-AILABS voices: not uploaded
    (folder / "mailabs" / "other.wav").write_bytes(b"x")


def all_files(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file()
    }


def test_packing_and_unpacking_give_back_the_same_files(tmp_path):
    fake_dataset(tmp_path / "data")
    contents = hub.pack_folders(
        tmp_path / "data", tmp_path / "staging", size=10_000
    )
    assert (
        len(contents["parts"]["training"]["packs"]) > 1
    )  # small packs: there are many of them
    hub.unpack_folders(
        tmp_path / "staging", tmp_path / "copy", parts=("training", "raw")
    )
    originals = all_files(tmp_path / "data")
    del originals["mailabs/other.wav"]
    assert all_files(tmp_path / "copy") == originals


def test_by_default_only_what_training_needs_is_downloaded(tmp_path):
    fake_dataset(tmp_path / "data")
    hub.pack_folders(tmp_path / "data", tmp_path / "staging")
    extracted = hub.unpack_folders(tmp_path / "staging", tmp_path / "copy")
    assert extracted == 36
    assert not (tmp_path / "copy" / "raw").exists()
    assert (tmp_path / "copy" / "manifest.jsonl").exists()


def test_a_damaged_pack_is_caught(tmp_path):
    fake_dataset(tmp_path / "data")
    contents = hub.pack_folders(tmp_path / "data", tmp_path / "staging")
    pack = (
        tmp_path / "staging" / contents["parts"]["training"]["packs"][0]["name"]
    )
    data = bytearray(pack.read_bytes())
    data[5000] ^= 1  # a single flipped bit
    pack.write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="damaged"):
        hub.unpack_folders(tmp_path / "staging", tmp_path / "copy")


def test_the_card_cites_the_mailabs_license(tmp_path):
    fake_dataset(tmp_path / "data")
    text = hub.card(hub.pack_folders(tmp_path / "data", tmp_path / "staging"))
    assert "LICENSE-M-AILABS.txt" in text and "M-AILABS" in text
    assert "Redistribution" in hub.LICENSE.read_text()


@pytest.mark.parametrize(
    "token, expected",
    [
        ({"role": "write"}, True),
        ({"role": "read"}, False),
        ({"role": "fineGrained", "fineGrained": {"scoped": [
            {"entity": {"type": "dataset", "name": "io/tts"}, "permissions": ["repo.content.read", "repo.write"]}]}}, True),
        ({"role": "fineGrained", "fineGrained": {"scoped": [
            {"entity": {"type": "user", "name": "io"}, "permissions": ["repo.write"]}]}}, True),
        ({"role": "fineGrained", "fineGrained": {"scoped": [
            {"entity": {"type": "dataset", "name": "io/other"}, "permissions": ["repo.write"]}]}}, False),
        ({}, None),
    ],
)  # fmt: skip
def test_write_permission_from_the_token(token, expected):
    assert hub.can_write({"auth": {"accessToken": token}}, "io/tts") is expected


class FakeApi:
    def __init__(self, private=True, exists=True):
        self.private, self.exists = private, exists

    def whoami(self):
        return {"name": "io", "auth": {"accessToken": {"role": "write"}}}

    def repo_info(self, repo, repo_type):
        if not self.exists:
            from huggingface_hub.errors import RepositoryNotFoundError

            raise RepositoryNotFoundError.__new__(
                RepositoryNotFoundError
            )  # without a real HTTP response
        return type("Info", (), {"private": self.private})()


def test_never_uploads_to_a_public_repository():
    pytest.importorskip("huggingface_hub")
    hub.check("io/tts", FakeApi(private=True))
    with pytest.raises(SystemExit, match="PUBLIC"):
        hub.check("io/tts", FakeApi(private=False))
    with pytest.raises(SystemExit, match="does not exist"):
        hub.check("io/tts", FakeApi(exists=False))


def test_the_staging_folder_cannot_contain_the_dataset(tmp_path):
    pytest.importorskip("huggingface_hub")
    fake_dataset(tmp_path / "data")
    with pytest.raises(SystemExit, match="staging"):
        hub.upload("io/tts", tmp_path / "data", tmp_path, api=FakeApi())
    assert (tmp_path / "data" / "manifest.jsonl").exists()


def test_the_card_has_an_https_license_link(tmp_path):
    """Hugging Face rejects the card if license_link is not an https address."""
    fake_dataset(tmp_path / "data")
    text = hub.card(hub.pack_folders(tmp_path / "data", tmp_path / "staging"))
    row = next(r for r in text.splitlines() if r.startswith("license_link:"))
    assert row.split(": ", 1)[1].startswith("https://")


class RecordingApi(FakeApi):
    def upload_folder(self, repo_id, repo_type, folder_path, commit_message, path_in_repo=None):
        self.uploaded = sorted(
            p.relative_to(folder_path).as_posix()
            for p in folder_path.rglob("*")
            if p.is_file()
        )

    def list_repo_files(self, repo, repo_type):
        return self.uploaded


def test_reuses_packs_already_built(tmp_path):
    pytest.importorskip("huggingface_hub")
    fake_dataset(tmp_path / "data")
    staging = tmp_path / "staging"
    hub.pack_folders(tmp_path / "data", staging)
    (
        tmp_path / "data" / "clip" / "c000.wav"
    ).unlink()  # if it rebuilt the packs, this file would be missing
    api = RecordingApi()
    hub.upload("io/tts", tmp_path / "data", staging, api=api, reuse=True)
    assert "README.md" in api.uploaded and "LICENSE-M-AILABS.txt" in api.uploaded
    assert (
        not staging.exists()
    )  # after a verified upload, the local packs are deleted


class ApiWithFolders(RecordingApi):
    def upload_folder(
        self, repo_id, repo_type, folder_path, commit_message, path_in_repo=None
    ):
        before = (path_in_repo + "/") if path_in_repo else ""
        self.uploaded = sorted(
            before + p.relative_to(folder_path).as_posix()
            for p in folder_path.rglob("*")
            if p.is_file()
        )


def test_uploads_to_a_subfolder_with_the_synthetic_card(tmp_path):
    pytest.importorskip("huggingface_hub")
    fake_dataset(tmp_path / "data")
    (tmp_path / "data" / "raw" / "check_log.jsonl").write_text(
        "{}\n"
    )  # the mark of aria.synthetic
    (tmp_path / "voice").mkdir()
    (tmp_path / "voice" / "voice6.json").write_text("{}")
    api = ApiWithFolders()
    hub.upload(
        "io/tts",
        tmp_path / "data",
        tmp_path / "staging",
        api=api,
        prefix="voce6",
        voice=tmp_path / "voice",
    )
    assert all(f.startswith("voce6/") for f in api.uploaded)
    assert "voce6/voice/voice6.json" in api.uploaded and "voce6/README.md" in api.uploaded


def test_old_italian_contents_are_understood():
    from aria.legacy import convert_contents

    old = {"creato": "2026-11-24", "parti": {"addestramento": {"cartelle": ["clip", "misure", "insegnante"],
           "pacchi": [{"nome": "pacchi/addestramento-000.tar", "file": 3, "byte": 10, "sha256": "x"}]}}}  # fmt: skip
    new = convert_contents(old)
    assert new["created"] == "2026-11-24"
    assert new["parts"]["training"]["folders"] == ["clip", "features", "teacher"]
    assert new["parts"]["training"]["packs"][0] == {"name": "pacchi/addestramento-000.tar", "files": 3, "bytes": 10,
                                                    "sha256": "x"}  # fmt: skip
