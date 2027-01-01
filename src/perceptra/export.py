"""Write COCO and YOLO datasets, check them, and trace labels back to their origin."""

import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from perceptra.labels import current_labels, is_reviewed
from perceptra.runs import key_of

SPLITS = ("train", "val")
SELECTIONS = ("all", "passed")


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def _clipped(a, frame, min_side):
    x1, y1 = max(0.0, a["x1"]), max(0.0, a["y1"])
    x2, y2 = min(float(frame["width"]), a["x2"]), min(float(frame["height"]), a["y2"])
    return (x1, y1, x2 - x1, y2 - y1) if min(x2 - x1, y2 - y1) >= min_side else None


def link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _write_split(folder, split, frames, labels_of, categories, work, version_id, info, next_id,
                 min_side):
    """Write one split and return its label index rows."""
    index_of = {c["name"]: i for i, c in enumerate(categories)}
    images, annotations, index = [], [], []
    for frame in frames:
        source = work / frame["image_path"]
        name = f"{frame['frame_id']}{source.suffix}"
        link_or_copy(source, folder / "images" / split / name)
        w, h = frame["width"], frame["height"]
        images.append({
            "id": len(images) + 1, "file_name": f"images/{split}/{name}", "width": w, "height": h,
            "frame_id": frame["frame_id"], "frame_index": frame["frame_index"],
            "timestamp_ns": frame["timestamp_ns"], "metadata": frame["metadata"],
        })
        lines = []
        for a in labels_of.get(frame["frame_id"], ()):
            box = _clipped(a, frame, min_side)
            if box is None:
                continue
            x, y, bw, bh = box
            cls = index_of[a["class_name"]]
            annotations.append({
                "id": next_id, "image_id": len(images), "category_id": cls + 1,
                "bbox": [round(v, 3) for v in box], "area": round(bw * bh, 3), "iscrowd": 0,
                "segmentation": [], "score": a["score"], "track_id": a["track_id"],
                "annotation_id": a["annotation_id"], "run_id": a["run_id"],
                "model": a["model"],
            })
            lines.append(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                         f"{bw / w:.6f} {bh / h:.6f}")
            index.append({
                "dataset_version_id": version_id, "coco_annotation_id": next_id,
                "yolo_file": f"labels/{split}/{frame['frame_id']}.txt", "yolo_line": len(lines),
                "annotation_id": a["annotation_id"], "frame_id": frame["frame_id"],
                "run_id": a["run_id"],
            })
            next_id += 1
        label_file = folder / "labels" / split / f"{frame['frame_id']}.txt"
        label_file.parent.mkdir(parents=True, exist_ok=True)
        label_file.write_text("".join(line + "\n" for line in lines))
    _dump(folder / "annotations" / f"instances_{split}.json", {
        "info": info, "licenses": [], "images": images, "annotations": annotations,
        "categories": [{"id": i + 1, "name": c["name"], "definition": c.get("definition", "")}
                       for i, c in enumerate(categories)],
    })
    return index


def _with_suggestions(store, found, relabel_run_id):
    """The labels with those of the relabel run in place of the ones they were made from."""
    new = {a["parent_id"]: a for a in store.annotations(relabel_run_id)}
    return [new.get(a["annotation_id"], a) for a in found]


def _select(store, track_run, labels, check_run_id):
    """The labels to export by the chosen rule, how many it leaves out, and the runs behind them.

    A label that a person has reviewed counts as passed.
    """
    if labels not in SELECTIONS:
        raise ValueError(f"labels must be {' or '.join(SELECTIONS)}, not {labels!r}")
    found, reviews = current_labels(store, track_run["run_id"])
    runs = [store.one("runs", run_id=r) for r in reversed(reviews)]
    if labels == "all":
        return found, 0, runs, {"reviews": reviews} if reviews else {}
    if not check_run_id:
        raise ValueError("exporting only passed labels needs a quality check run")
    check_run = store.one("runs", run_id=check_run_id)
    if check_run["input_runs"][0] != track_run["run_id"]:
        raise ValueError(f"check run {check_run_id} belongs to other tracks")
    status = store.checks(check_run_id)
    kept = [a for a in found
            if is_reviewed(a) or status[a["annotation_id"]]["status"] == "passed"]
    choice = {"labels": labels, "check_run": check_run_id}
    return kept, len(found) - len(kept), [*runs, check_run], \
        {**choice, "reviews": reviews} if reviews else choice


def export_dataset(recording_id, store, work, out, val_fraction, min_side, track_run_id=None,
                   labels="all", check_run_id=None, relabel_run_id=None, thin_run_id=None):
    """Write a dataset version. The same input and settings always give the same version."""
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be at least 0 and below 1")
    work, out = Path(work), Path(out)
    recording = store.one("recordings", recording_id=recording_id)
    track_run = store.one("runs", run_id=track_run_id) if track_run_id else store.one(
        "runs", stage="track", recording_id=recording_id)
    detect_run = store.one("runs", run_id=track_run["input_runs"][0])
    classes = store.one("class_versions",
                        class_version_id=detect_run["settings"]["class_version_id"])
    # Only choices that differ from the default enter the key, so older version ids stay valid.
    selected, left_out, runs, choice = _select(store, track_run, labels, check_run_id)
    if relabel_run_id:
        selected = _with_suggestions(store, selected, relabel_run_id)
        relabel_run = store.one("runs", run_id=relabel_run_id)
        runs = [*runs, relabel_run, store.one("runs", run_id=relabel_run["input_runs"][1])]
        choice = {**choice, "relabel": relabel_run_id}
    frames = store.frames(recording_id, sampled_only=True)
    cut = len(frames) - math.floor(len(frames) * val_fraction)
    parts = frames[:cut], frames[cut:]
    if thin_run_id:
        runs = [*runs, store.one("runs", run_id=thin_run_id)]
        choice = {**choice, "thin": thin_run_id}
        kept = set(runs[-1]["stats"]["frame_ids"])
        parts = tuple([f for f in part if f["frame_id"] in kept] for part in parts)
        selected = [a for a in selected if a["frame_id"] in kept]
    settings = {"val_fraction": val_fraction, "min_side": min_side}
    version_id = "ds_" + key_of(track_run=track_run["run_id"], settings=settings, **choice)[:12]
    folder = out / version_id
    if store.rows("dataset_versions", dataset_version_id=version_id) and folder.is_dir():
        return version_id

    labels_of = defaultdict(list)
    for a in selected:
        labels_of[a["frame_id"]].append(a)
    runs = [*runs, track_run, detect_run]
    reviewed = sum(map(is_reviewed, selected))
    images = sum(map(len, parts))
    info = {
        "description": "Labels made by models, not checked by a person" if not reviewed else
                       f"Labels made by models; a person checked {reviewed} of {len(selected)}",
        "reviewed_labels": reviewed,
        "version": version_id, "recording_id": recording_id, "view": recording["view"],
        "simulated": recording["simulated"], "class_version_id": classes["class_version_id"],
        "classes_approved": classes["approved"],
        "settings": {**settings, "labels": labels}, "runs": [r["run_id"] for r in runs],
    }
    partial = out / f".{version_id}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    index = []
    for split, part in zip(SPLITS, parts, strict=True):
        for kind in ("images", "labels"):
            (partial / kind / split).mkdir(parents=True, exist_ok=True)
        index += _write_split(partial, split, part, labels_of, classes["classes"], work,
                              version_id, info, len(index) + 1, min_side)
    (partial / "data.yaml").write_text(yaml.safe_dump({
        "train": "images/train", "val": "images/val",
        "names": {i: c["name"] for i, c in enumerate(classes["classes"])},
    }, sort_keys=False))
    keep = ("run_id", "stage", "model", "revision", "settings", "prompts", "input_runs",
            "created_at", "stats")
    _dump(partial / "provenance.json", {
        "dataset": info, "recording": recording, "classes": classes,
        "runs": [{k: r[k] for k in keep} for r in runs], "labels": index,
    })
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(partial, folder)

    if not store.rows("dataset_versions", dataset_version_id=version_id):
        counts = Counter(a["class_name"] for rows in labels_of.values() for a in rows)
        store.append("dataset_labels", index)
        store.append("dataset_versions", [{
            "dataset_version_id": version_id, "recording_id": recording_id,
            "track_run_id": track_run["run_id"], "simulated": recording["simulated"],
            "class_version_id": classes["class_version_id"], "path": version_id,
            "stats": {"images": images, "frames_left_out": len(frames) - images,
                      "labels": len(index), "per_class": dict(counts),
                      "selection": labels, "left_out": left_out, "reviewed": reviewed},
        }])
    return version_id


def exported_frames(folder):
    """Ids of the frames in an exported dataset."""
    return {image["frame_id"] for split in SPLITS for image in json.loads(
        (Path(folder) / "annotations" / f"instances_{split}.json").read_text())["images"]}


def trace(store, dataset_version_id, coco_annotation_id):
    """Everything behind one exported label: frame, model runs and class list."""
    row = store.one("dataset_labels", dataset_version_id=dataset_version_id,
                    coco_annotation_id=coco_annotation_id)
    chain = [store.one("annotations", annotation_id=row["annotation_id"])]
    while chain[-1]["parent_id"]:
        chain.append(store.one("annotations", annotation_id=chain[-1]["parent_id"]))
    version = store.one("dataset_versions", dataset_version_id=dataset_version_id)
    frame = store.one("frames", frame_id=row["frame_id"])
    quality = [r for a in chain for r in store.rows("quality_checks",
                                                    annotation_id=a["annotation_id"])]
    return {
        "annotations": chain, "frame": frame, "quality": quality[-1] if quality else None,
        "recording": store.one("recordings", recording_id=frame["recording_id"]),
        "runs": [store.one("runs", run_id=a["run_id"]) for a in chain],
        "class_version": store.one("class_versions",
                                   class_version_id=version["class_version_id"]),
    }


def _check_coco(folder, split, known, problems):
    coco = json.loads((folder / "annotations" / f"instances_{split}.json").read_text())
    images = {i["id"]: i for i in coco["images"]}
    categories = {c["id"] for c in coco["categories"]}
    if len(images) != len(coco["images"]):
        problems.append(f"{split}: image ids repeat")
    for image in coco["images"]:
        if not (folder / image["file_name"]).is_file():
            problems.append(f"{split}: missing file {image['file_name']}")
    per_image = Counter()
    for a in coco["annotations"]:
        where = f"{split}: annotation {a['id']}"
        image = images.get(a["image_id"])
        if image is None:
            problems.append(f"{where} points to no image")
            continue
        per_image[image["frame_id"]] += 1
        if a["category_id"] not in categories:
            problems.append(f"{where} has unknown category {a['category_id']}")
        x, y, w, h = a["bbox"]
        slack = 0.01
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > image["width"] + slack \
                or y + h > image["height"] + slack:
            problems.append(f"{where} is empty or outside its image")
        if known.get(a["id"]) != (a["annotation_id"], image["frame_id"], a["run_id"]):
            problems.append(f"{where} does not resolve to a stored label ({a['annotation_id']})")
    return images, per_image, len(categories), [a["id"] for a in coco["annotations"]]


def _check_yolo(folder, split, images, per_image, class_count, problems):
    for image in images.values():
        path = folder / "labels" / split / f"{image['frame_id']}.txt"
        lines = path.read_text().splitlines() if path.is_file() else []
        if len(lines) != per_image[image["frame_id"]]:
            problems.append(f"YOLO {path.name}: {len(lines)} lines, but COCO has "
                            f"{per_image[image['frame_id']]} labels")
        for line in lines:
            cls, *box = line.split()
            if not cls.isdigit() or int(cls) >= class_count or len(box) != 4 \
                    or not all(0 <= float(v) <= 1 for v in box):
                problems.append(f"YOLO {path.name}: bad line {line!r}")


def validate_dataset(folder, store):
    """List everything wrong with an exported dataset; an empty list means it is sound."""
    folder, problems, ids = Path(folder), [], []
    # One joined query checks that every label reaches a frame, a finished run and a recording.
    known = {
        r["coco_annotation_id"]: (r["annotation_id"], r["frame_id"], r["run_id"])
        for r in store.query(
            "SELECT l.* FROM dataset_labels l JOIN annotations a USING (annotation_id) "
            "JOIN frames f ON f.frame_id = l.frame_id AND f.frame_id = a.frame_id "
            "JOIN runs r ON r.run_id = l.run_id AND r.run_id = a.run_id "
            "JOIN recordings c ON c.recording_id = f.recording_id "
            "WHERE l.dataset_version_id = ?", [folder.name])
    }
    for split in SPLITS:
        images, per_image, classes, found = _check_coco(folder, split, known, problems)
        _check_yolo(folder, split, images, per_image, classes, problems)
        ids += found
    if len(ids) != len(set(ids)):
        problems.append("annotation ids repeat")
    if len(ids) != len(known):
        problems.append(f"{len(ids)} labels in the files but {len(known)} in the store")
    return problems
