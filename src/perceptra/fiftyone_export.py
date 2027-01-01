"""Opens an exported dataset in FiftyOne, an optional tool for looking through labelled pictures.

FiftyOne keeps its own database outside this project. Pictures are linked, not copied.
"""

import json
from collections import defaultdict
from pathlib import Path

from perceptra.export import SPLITS
from perceptra.labels import is_reviewed

FIELD = "perceptra"  # name of the label field in FiftyOne


def check_records(store, version_id):
    """What the newest quality check said about each label of a dataset, by annotation id.

    A label that a person has reviewed is `reviewed`, whatever the check said before.
    """
    version = store.one("dataset_versions", dataset_version_id=version_id)
    runs = [r for r in store.rows("runs", stage="check", recording_id=version["recording_id"])
            if r["input_runs"][0] == version["track_run_id"]]
    checked = store.checks(runs[-1]["run_id"]) if runs else {}
    reviewed = {a["annotation_id"]: {"status": "reviewed", "reasons": []}
                for a in store.dataset_annotations(version_id) if is_reviewed(a)}
    return {**checked, **reviewed}


def _label(annotation, image, names, checks):
    """One box in FiftyOne's form: sides as shares of the picture, with where it came from."""
    x, y, w, h = annotation["bbox"]
    check = checks.get(annotation["annotation_id"]) or {"status": "unchecked", "reasons": []}
    return {
        "label": names[annotation["category_id"]],
        "bounding_box": [x / image["width"], y / image["height"],
                         w / image["width"], h / image["height"]],
        "confidence": annotation["score"], "index": annotation["track_id"],
        "annotation_id": annotation["annotation_id"], "run_id": annotation["run_id"],
        "model": annotation.get("model"),  # missing in datasets from before it was recorded
        "check": check["status"],
        "reasons": [f"{r['check']}: {r['detail']}" for r in check["reasons"]],
    }


def samples(folder, checks):
    """The pictures of an exported dataset with their labels, as plain values.

    `checks` holds a status and reasons by annotation id.
    """
    folder, found = Path(folder).resolve(), []
    for split in SPLITS:
        path = folder / "annotations" / f"instances_{split}.json"
        if not path.is_file():
            raise ValueError(f"there is no dataset in {folder}")
        coco = json.loads(path.read_text())
        names = {c["id"]: c["name"] for c in coco["categories"]}
        labels = defaultdict(list)
        for annotation in coco["annotations"]:
            labels[annotation["image_id"]].append(annotation)
        found += [{
            "filepath": str(folder / image["file_name"]), "tags": [split],
            **{key: image[key] for key in ("frame_id", "frame_index", "timestamp_ns")},
            "labels": [_label(a, image, names, checks) for a in labels[image["id"]]],
        } for image in coco["images"]]
    return found


def open_in_fiftyone(folder, checks, name):
    """Add an exported dataset to FiftyOne's database under a new name, and return it."""
    found = samples(folder, checks)
    try:
        import fiftyone as fo
    except ImportError:
        raise ValueError("FiftyOne is not installed; start the command with `uv run --extra fiftyone`") from None
    if fo.dataset_exists(name):
        raise ValueError(f"FiftyOne already has a dataset called {name}; choose another with --name")
    dataset = fo.Dataset(name, persistent=True)
    dataset.add_samples([
        fo.Sample(**{k: v for k, v in sample.items() if k != "labels"}, **{
            FIELD: fo.Detections(detections=[fo.Detection(**a) for a in sample["labels"]])})
        for sample in found])
    return dataset
