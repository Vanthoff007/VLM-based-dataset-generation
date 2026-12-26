"""Uploads run against an in-memory stand-in for the Hugging Face service; no network needed."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
import yaml
from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import LocalTokenNotFoundError, RepositoryNotFoundError

from perceptra import hub
from perceptra.cli import main
from perceptra.hub import plan_upload, signed_in_user, upload

SOURCE = {"title": "Crossing", "author": "Clip author", "page": "https://example.org/clip",
          "licence": "cc-by-sa-4.0"}


class FakeHub:
    """Keeps repositories in memory with the few calls Perceptra uses."""

    def __init__(self, user="tester"):
        self.user, self.repos, self.fail_folder = user, {}, False

    def whoami(self):
        if self.user is None:
            raise LocalTokenNotFoundError("no token")
        return {"name": self.user}

    def repo_info(self, repo_id, *, repo_type):
        assert repo_type == "dataset"
        if repo_id not in self.repos:
            response = httpx2.Response(404, request=httpx2.Request("GET", "https://hub.test"))
            raise RepositoryNotFoundError("missing", response=response)
        repo = self.repos[repo_id]
        readme = repo["files"].get("README.md", b"").decode()
        head = yaml.safe_load(readme.split("---")[1]) if readme.startswith("---") else {}
        return SimpleNamespace(private=repo["private"], tags=head.get("tags", []),
                               siblings=[SimpleNamespace(rfilename=f) for f in repo["files"]])

    def create_repo(self, repo_id, *, repo_type, private):
        assert repo_type == "dataset" and repo_id not in self.repos
        self.repos[repo_id] = {"private": private, "files": {".gitattributes": b""}, "tags": {}}

    def create_commit(self, repo_id, operations, *, commit_message, repo_type):
        files = self.repos[repo_id]["files"]
        for op in operations:
            if isinstance(op, CommitOperationAdd):
                content = op.path_or_fileobj
                files[op.path_in_repo] = (content if isinstance(content, bytes)
                                          else Path(content).read_bytes())
            else:
                del files[op.path_in_repo]

    def upload_folder(self, *, repo_id, folder_path, commit_message, repo_type):
        if self.fail_folder:
            raise OSError("connection lost")
        for path in Path(folder_path).rglob("*"):
            if path.is_file():
                name = path.relative_to(folder_path).as_posix()
                self.repos[repo_id]["files"][name] = path.read_bytes()

    def create_tag(self, repo_id, *, tag, repo_type, exist_ok):
        self.repos[repo_id]["tags"][tag] = dict(self.repos[repo_id]["files"])


def write_dataset(root, version="ds_1", recording="rec_1", frames=("f0", "f1")):
    folder = root / version
    for split, frame in zip(("train", "val"), frames, strict=True):
        for kind in ("images", "labels", "annotations"):
            (folder / kind / split if kind != "annotations" else folder / kind).mkdir(
                parents=True, exist_ok=True)
        (folder / "images" / split / f"{frame}.jpg").write_bytes(b"jpg" + frame.encode())
        (folder / "labels" / split / f"{frame}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        (folder / "annotations" / f"instances_{split}.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": f"images/{split}/{frame}.jpg", "frame_id": frame,
                        "timestamp_ns": 5, "width": 64, "height": 48}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4],
                             "annotation_id": "a1", "run_id": "r1"}],
            "categories": [{"id": 1, "name": "car"}]}))
    (folder / "data.yaml").write_text("names: {0: car}\n")
    (folder / "provenance.json").write_text(json.dumps({
        "dataset": {"version": version, "recording_id": recording, "simulated": False},
        "recording": {"recording_id": recording, "file_name": "My Clip_01.mp4", "width": 64,
                      "height": 48, "sample_fps": 10.0, "view": "top-down"},
        "runs": [{"stage": "detect", "model": "org/detector", "revision": "abc"}]}))
    return folder


@pytest.fixture
def folder(tmp_path):
    return write_dataset(tmp_path / "datasets")


def test_a_new_dataset_goes_to_a_private_repository_named_after_the_clip(folder):
    api = FakeHub()

    url = upload(plan_upload(folder, SOURCE), api)

    assert url == "https://huggingface.co/datasets/tester/perceptra-my-clip-01"
    repo = api.repos["tester/perceptra-my-clip-01"]
    assert repo["private"] is True
    assert repo["files"]["images/train/f0.jpg"] == b"jpgf0"
    assert {"README.md", "data.yaml", "provenance.json", "annotations/instances_val.json",
            "labels/val/f1.txt"} <= set(repo["files"])
    assert "ds_1" in repo["tags"]


def test_an_upload_never_goes_to_a_public_repository(folder):
    api = FakeHub()
    upload(plan_upload(folder, SOURCE), api)
    repo = api.repos["tester/perceptra-my-clip-01"]
    repo["private"] = False
    before = dict(repo["files"])

    with pytest.raises(ValueError, match="public"):
        upload(plan_upload(write_dataset(folder.parent, "ds_2"), SOURCE), api)
    assert repo["files"] == before


def test_a_repository_that_came_out_public_gets_no_files(folder, monkeypatch):
    api = FakeHub()
    create = api.create_repo
    monkeypatch.setattr(api, "create_repo",
                        lambda repo_id, *, repo_type, private: create(
                            repo_id, repo_type=repo_type, private=False))

    with pytest.raises(ValueError, match="public"):
        upload(plan_upload(folder, SOURCE), api)
    assert set(api.repos["tester/perceptra-my-clip-01"]["files"]) == {".gitattributes"}


def test_a_new_version_replaces_the_files_and_keeps_the_old_version_under_its_tag(folder):
    api = FakeHub()
    upload(plan_upload(folder, SOURCE), api)

    upload(plan_upload(write_dataset(folder.parent, "ds_2", frames=("f0", "f9")), SOURCE), api)

    repo = api.repos["tester/perceptra-my-clip-01"]
    assert "images/val/f9.jpg" in repo["files"]
    assert "images/val/f1.jpg" not in repo["files"]
    assert ".gitattributes" in repo["files"]
    assert "images/val/f1.jpg" in repo["tags"]["ds_1"]


@pytest.mark.parametrize("files", [{"README.md": b"mine"}, {"thesis.csv": b"1"}])
def test_a_repository_with_other_content_is_left_alone(folder, files):
    api = FakeHub()
    api.repos["tester/other"] = {"private": True, "files": dict(files), "tags": {}}

    with pytest.raises(ValueError, match="other content"):
        upload(plan_upload(folder, SOURCE), api, repo="other")
    assert api.repos["tester/other"]["files"] == files


def test_two_clips_with_the_same_name_do_not_overwrite_each_other(folder):
    api = FakeHub()
    upload(plan_upload(folder, SOURCE), api)

    with pytest.raises(ValueError, match="other content"):
        upload(plan_upload(write_dataset(folder.parent, "ds_2", "rec_2"), SOURCE), api)


def test_an_interrupted_upload_has_no_version_tag_and_can_be_repeated(folder):
    api = FakeHub()
    api.fail_folder = True
    with pytest.raises(OSError, match="connection lost"):
        upload(plan_upload(folder, SOURCE), api)
    assert api.repos["tester/perceptra-my-clip-01"]["tags"] == {}

    api.fail_folder = False
    upload(plan_upload(folder, SOURCE), api)

    assert "ds_1" in api.repos["tester/perceptra-my-clip-01"]["tags"]


def test_the_page_says_labels_are_unchecked_and_credits_the_source(folder):
    card = plan_upload(folder, SOURCE).extra["README.md"].decode()

    head = yaml.safe_load(card.split("---")[1])
    assert head["license"] == "cc-by-sa-4.0"
    assert {"split": "train", "path": "images/train/**"} in head["configs"][0]["data_files"]
    assert "not been checked by a person" in card
    assert "[Crossing](https://example.org/clip) by Clip author" in card
    assert "| car | 1 | 1 |" in card
    assert "org/detector" in card


def test_the_page_says_how_many_labels_a_person_checked(folder):
    path = folder / "provenance.json"
    provenance = json.loads(path.read_text())
    provenance["dataset"]["reviewed_labels"] = 1
    path.write_text(json.dumps(provenance))

    card = plan_upload(folder, SOURCE).extra["README.md"].decode()

    assert "A person has checked 1 of the 2 labels" in card
    assert "not been checked by a person" not in card


def test_an_unknown_source_is_stated_and_no_licence_is_claimed(folder):
    card = plan_upload(folder, None).extra["README.md"].decode()

    assert "license" not in yaml.safe_load(card.split("---")[1])
    assert "source and licence of this clip have not been recorded" in card


def test_image_rows_carry_their_boxes_for_the_online_viewer(folder):
    rows = plan_upload(folder, SOURCE).extra["images/train/metadata.jsonl"].decode().splitlines()

    assert json.loads(rows[0]) == {
        "file_name": "f0.jpg", "frame_id": "f0", "timestamp_ns": 5,
        "objects": {"bbox": [[1, 2, 3, 4]], "categories": ["car"]}}


def test_planning_leaves_the_local_dataset_unchanged(folder):
    before = sorted(folder.rglob("*"))
    plan_upload(folder, SOURCE)
    assert sorted(folder.rglob("*")) == before


def test_too_many_images_in_one_folder_is_refused_before_uploading(folder, monkeypatch):
    monkeypatch.setattr(hub, "MAX_FOLDER_ENTRIES", 1)
    with pytest.raises(ValueError, match="sample_fps"):
        plan_upload(folder, SOURCE)


def test_without_a_sign_in_the_error_says_what_to_do():
    with pytest.raises(ValueError, match="hf auth login"):
        signed_in_user(FakeHub(user=None))


def test_run_with_upload_checks_the_sign_in_before_any_work(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("perceptra.cli.HfApi", lambda: FakeHub(user=None))

    assert main(["run", "missing.mp4", "--upload"]) == 1
    assert "hf auth login" in capsys.readouterr().err


def test_a_dataset_that_fails_its_checks_is_not_uploaded(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    api = FakeHub()
    monkeypatch.setattr("perceptra.cli.HfApi", lambda: api)
    write_dataset(tmp_path / "outputs" / "datasets")  # its labels are not in the store

    assert main(["upload", "ds_1"]) == 1
    assert "failed its checks" in capsys.readouterr().err
    assert api.repos == {}


def test_a_dry_run_needs_no_account_and_uploads_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("perceptra.cli.HfApi", lambda: FakeHub(user=None))
    monkeypatch.setattr("perceptra.cli.validate_dataset", lambda *_: [])
    write_dataset(tmp_path / "outputs" / "datasets")
    notes = tmp_path / "data" / "raw" / "clips.yaml"
    notes.parent.mkdir(parents=True)
    notes.write_text(yaml.safe_dump({"My Clip_01.mp4": {"source": SOURCE}}))

    assert main(["upload", "ds_1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "perceptra-my-clip-01" in out and "cc-by-sa-4.0" in out and "nothing uploaded" in out
