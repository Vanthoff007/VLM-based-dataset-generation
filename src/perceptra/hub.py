"""Upload finished datasets to private Hugging Face dataset repositories.

One clip has one repository, and every dataset version becomes a tag in it. Repositories are
created private, and nothing is ever sent to a public one: making a dataset public is a
decision for a person, on the Hugging Face website.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import LocalTokenNotFoundError, RepositoryNotFoundError

from perceptra.export import SPLITS

SITE = "https://huggingface.co/datasets"
MAX_FOLDER_ENTRIES = 10_000  # limit of Hugging Face repositories
KEPT = {".gitattributes"}    # made by Hugging Face itself


@dataclass(frozen=True)
class UploadPlan:
    folder: Path
    version: str
    recording_id: str
    repo_name: str
    licence: str | None
    extra: dict      # path in the repository -> bytes or a local file, beside the dataset itself
    files: tuple     # every path the repository will hold
    size: int        # bytes


def signed_in_user(api: HfApi) -> str:
    try:
        return api.whoami()["name"]
    except LocalTokenNotFoundError:
        raise ValueError("not signed in to Hugging Face; run `uv run hf auth login` in a "
                         "terminal and try again") from None


def _viewer_rows(coco: dict) -> bytes:
    """One line per image with its boxes, in the form the online dataset viewer reads."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = {i["id"]: {"bbox": [], "categories": []} for i in coco["images"]}
    for a in coco["annotations"]:
        boxes[a["image_id"]]["bbox"].append(a["bbox"])
        boxes[a["image_id"]]["categories"].append(names[a["category_id"]])
    return "".join(json.dumps({
        "file_name": Path(i["file_name"]).name, "frame_id": i["frame_id"],
        "timestamp_ns": i["timestamp_ns"], "objects": boxes[i["id"]],
    }) + "\n" for i in coco["images"]).encode()


def _credit(source: dict | None) -> str:
    if not source:
        return ("The source and licence of this clip have not been recorded. Do not share this "
                "dataset until they are known.")
    title = source.get("title", "Source clip")
    linked = f"[{title}]({source['page']})" if source.get("page") else title
    text = linked + (f" by {source['author']}" if source.get("author") else "")
    text += f", licence `{source['licence']}`." if source.get("licence") else ", licence unknown."
    return text + (f" {source['changes']}" if source.get("changes") else "")


def _card(provenance: dict, cocos: dict, source: dict | None, has_preview: bool) -> bytes:
    dataset, recording = provenance["dataset"], provenance["recording"]
    head = {
        "pretty_name": f"Perceptra: {Path(recording['file_name']).stem}",
        "task_categories": ["object-detection"],
        "tags": ["perceptra", dataset["recording_id"]],
        "configs": [{"config_name": "default", "drop_labels": True, "data_files": [
            {"split": split, "path": f"images/{split}/**"} for split in SPLITS
            if cocos[split]["images"]]}],
    }
    if source and source.get("licence"):
        head["license"] = source["licence"]
    counts = {split: Counter(a["category_id"] for a in coco["annotations"])
              for split, coco in cocos.items()}
    table = "\n".join(
        f"| {c['name'].replace('|', '/')} | {counts['train'][c['id']]} | {counts['val'][c['id']]} |"
        for c in cocos["train"]["categories"])
    models = "\n".join(
        f"- {run['stage']}: `{run['model']}`"
        + (f", revision `{run['revision']}`" if run.get("revision") else "")
        for run in provenance["runs"])
    reviewed, total = dataset.get("reviewed_labels", 0), sum(sum(c.values()) for c in counts.values())
    checked = "**The labels were made by models and\nhave not been checked by a person.**" \
        if not reviewed else ("**The labels were made by models.** A person has checked "
                              f"{reviewed} of the {total} labels.")
    kind = "Simulated recording" if dataset["simulated"] else "Real video"
    preview = "\n`preview.webm` shows the clip with its labels drawn on.\n" if has_preview else ""
    return f"""---
{yaml.safe_dump(head, sort_keys=False, allow_unicode=True)}---

# {Path(recording['file_name']).stem}

Object detection dataset made from one clip with Perceptra. {checked} Their accuracy has not been measured.

{kind}, {recording['width']}x{recording['height']}, {recording['sample_fps'] or 'all'} frames per \
second, view: {recording['view'] or 'unknown'}. \
{len(cocos['train']['images'])} training and {len(cocos['val']['images'])} validation images. The \
validation part is the end of the clip.
{preview}
| Class | Training labels | Validation labels |
|---|---|---|
{table}

## Files

- `annotations/instances_train.json`, `annotations/instances_val.json`: COCO
- `images/`, `labels/`, `data.yaml`: YOLO
- `provenance.json`: the frame, model run and settings behind every label

Dataset version: `{dataset['version']}`. Every version is kept under a tag of that name.

## How the labels were made

{models}

## Source and licence

{_credit(source)}
""".encode()


def plan_upload(folder: Path, source: dict | None, preview: Path | None = None) -> UploadPlan:
    """Work out everything an upload would send. Needs no network and changes no files."""
    folder = Path(folder)
    provenance = json.loads((folder / "provenance.json").read_text())
    cocos = {s: json.loads((folder / "annotations" / f"instances_{s}.json").read_text())
             for s in SPLITS}
    extra = {f"images/{s}/metadata.jsonl": _viewer_rows(c) for s, c in cocos.items()
             if c["images"]}
    if preview and Path(preview).is_file():
        extra["preview.webm"] = Path(preview)
    extra["README.md"] = _card(provenance, cocos, source, "preview.webm" in extra)

    local = [p for p in folder.rglob("*") if p.is_file()]
    files = sorted({p.relative_to(folder).as_posix() for p in local} | set(extra))
    fullest, entries = Counter(str(Path(f).parent) for f in files).most_common(1)[0]
    if entries > MAX_FOLDER_ENTRIES:
        raise ValueError(f"{fullest} would hold {entries} files, but Hugging Face allows "
                         f"{MAX_FOLDER_ENTRIES}; use a shorter clip or a lower sample_fps")
    stem = Path(provenance["recording"]["file_name"]).stem.lower()
    size = sum(p.stat().st_size for p in local) + sum(
        len(v) if isinstance(v, bytes) else v.stat().st_size for v in extra.values())
    return UploadPlan(
        folder=folder, version=provenance["dataset"]["version"],
        recording_id=provenance["dataset"]["recording_id"],
        repo_name="perceptra-" + (re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:80] or "clip"),
        licence=(source or {}).get("licence"), extra=extra, files=tuple(files), size=size)


def _private_repo(api: HfApi, repo_id: str, recording_id: str) -> set:
    """Make sure the repository is private and belongs to this clip; return its files."""
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="dataset", private=True)
        info = api.repo_info(repo_id, repo_type="dataset")
    if info.private is not True:
        raise ValueError(f"{SITE}/{repo_id} is public, and Perceptra only uploads to private "
                         "datasets; make it private in its settings, or pass another --repo")
    files = {f.rfilename for f in info.siblings or ()} - KEPT
    if files and recording_id not in (info.tags or ()):
        raise ValueError(f"{SITE}/{repo_id} holds other content; pass another name with --repo")
    return files


def upload(plan: UploadPlan, api: HfApi, repo: str | None = None) -> str:
    """Send the dataset to its private repository and return the address of its page."""
    repo_id = repo or plan.repo_name
    if "/" not in repo_id:
        repo_id = f"{signed_in_user(api)}/{repo_id}"
    present = _private_repo(api, repo_id, plan.recording_id)
    message = f"Dataset version {plan.version}"
    # The page goes first, because it marks the repository as belonging to this clip. The tag
    # goes last, so a version that has a tag is complete and an interrupted one can be repeated.
    api.create_commit(repo_id, [
        CommitOperationAdd(name, data if isinstance(data, bytes) else str(data))
        for name, data in plan.extra.items()], commit_message=message, repo_type="dataset")
    api.upload_folder(repo_id=repo_id, folder_path=plan.folder, commit_message=message,
                      repo_type="dataset")
    stale = sorted(present - set(plan.files))
    if stale:
        api.create_commit(repo_id, [CommitOperationDelete(name) for name in stale],
                          commit_message=f"{message}: remove files of the previous version",
                          repo_type="dataset")
    api.create_tag(repo_id, tag=plan.version, repo_type="dataset", exist_ok=True)
    return f"{SITE}/{repo_id}"
