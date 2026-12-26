"""Review by a person, exchanged with CVAT as files in its "CVAT for images 1.1" format.

An export shows the doubtful labels and a random sample of the passed ones. An import stores
what the person decided as new records that name the label they replace. Nothing is overwritten.
"""

import hashlib
import json
import math
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.parsers import expat

from perceptra.export import link_or_copy
from perceptra.labels import REVIEW, active_reviews, current_labels, is_reviewed
from perceptra.runs import run_stage
from perceptra.store import new_id
from perceptra.tiling import Box, iou

# Raise this when the way decisions are read changes, so that stored results are not reused.
REVIEW_LOGIC = 1
SIDES = {"xtl": "x1", "ytl": "y1", "xbr": "x2", "ybr": "y2"}
ID, NOTE = "perceptra_id", "perceptra_note"
STEPS = """How to review these labels in CVAT

1. Create a task. In the label editor choose Raw and paste the contents of labels.json.
2. Add all files of the images folder and submit.
3. Open the task menu, choose Upload annotations, format "CVAT 1.1", and pick annotations.xml.
4. Look at every image. Fix wrong classes and boxes, delete boxes with no object of a listed
   class, and draw missing objects. Only doubtful labels and a small random sample are shown, so
   an object without a box may already have a label. Drawing it again is harmless.
   perceptra_note says why a label was doubted. Leave perceptra_id as it is.
5. When every image has been looked at, export the task as "CVAT for images 1.1" and run:

   uv run perceptra review-import {folder} <the exported file>

A box you leave unchanged is recorded as confirmed by a person, so do not import a task that is
only partly done.
"""


def _clip(a, frame):
    """The part of a box inside its frame, as shown in CVAT."""
    return {"x1": max(0.0, a["x1"]), "y1": max(0.0, a["y1"]),
            "x2": min(float(frame["width"]), a["x2"]), "y2": min(float(frame["height"]), a["y2"])}


def _pick(store, frames, labels, checks, settings):
    """Unseen labels to show, by frame: all doubtful ones and a repeatable sample of the rest."""
    shown = [a for a in labels if not is_reviewed(a) and min(
        (b := _clip(a, frames[a["frame_id"]]))["x2"] - b["x1"], b["y2"] - b["y1"]) > 0]
    status = {a["annotation_id"]: checks[a["annotation_id"]]["status"] for a in shown}
    passed = [a for a in shown if status[a["annotation_id"]] == "passed"]
    count = math.ceil(len(passed) * settings["passed_sample"])
    sample = {a["annotation_id"] for a in random.Random(settings["seed"]).sample(passed, count)}
    picked = defaultdict(list)
    for a in shown:
        if status[a["annotation_id"]] == "doubtful" or a["annotation_id"] in sample:
            picked[a["frame_id"]].append(a)
    order = sorted(picked, key=lambda f: frames[f]["frame_index"])
    limit = settings["max_frames"]
    if limit is not None and limit < 1:
        raise ValueError("max_frames must be at least 1")
    if limit and len(order) > limit:
        order = [order[int((k + 0.5) * len(order) / limit)] for k in range(limit)]
    return {f: picked[f] for f in order}


def export_review(store, work, out, track_run_id, check_run_id, settings):
    """Write a folder with everything CVAT needs, and return its path."""
    checks = store.checks(check_run_id)
    track_run = store.one("runs", run_id=track_run_id)
    detect_run = store.one("runs", run_id=track_run["input_runs"][0])
    classes = store.one("class_versions",
                        class_version_id=detect_run["settings"]["class_version_id"])["classes"]
    recording_id = track_run["recording_id"]
    frames = {f["frame_id"]: f for f in store.frames(recording_id)}
    labels, reviews = current_labels(store, track_run_id)
    picked = _pick(store, frames, labels, checks, settings)
    if not picked:
        raise ValueError("nothing to review: no doubtful label is left and none was sampled")

    export_id = new_id("rev")
    folder = Path(out) / export_id
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    images = {}
    for number, (frame_id, shown) in enumerate(picked.items()):
        frame = frames[frame_id]
        source = Path(work) / frame["image_path"]
        name = f"{frame['frame_index']:06d}_{frame_id}{source.suffix}"  # sorted by time in CVAT
        link_or_copy(source, folder / "images" / name)
        image = ET.SubElement(root, "image", id=str(number), name=name,
                              width=str(frame["width"]), height=str(frame["height"]))
        for a in shown:
            box, record = _clip(a, frame), checks[a["annotation_id"]]
            element = ET.SubElement(
                image, "box", label=a["class_name"], source="manual", occluded="0", z_order="0",
                **{key: f"{box[side]:.2f}" for key, side in SIDES.items()})
            ET.SubElement(element, "attribute", name=ID).text = a["annotation_id"]
            ET.SubElement(element, "attribute", name=NOTE).text = "; ".join(
                f"{r['check']}: {r['detail']}" for r in record["reasons"]) or "random sample"
        images[name] = {"frame_id": frame_id, "labels": {
            a["annotation_id"]: checks[a["annotation_id"]]["status"] for a in shown}}
    ET.indent(root)
    (folder / "annotations.xml").write_bytes(
        ET.tostring(root, encoding="utf-8", xml_declaration=True))
    texts = [{"name": n, "input_type": "text", "mutable": False, "values": [""],
              "default_value": ""} for n in (ID, NOTE)]
    (folder / "labels.json").write_text(json.dumps(
        [{"name": c["name"], "type": "rectangle", "attributes": texts} for c in classes],
        indent=1))
    (folder / "review.json").write_text(json.dumps({
        "export_id": export_id, "recording_id": recording_id, "track_run_id": track_run_id,
        "check_run_id": check_run_id, "reviews": reviews, "settings": settings,
        "classes": [c["name"] for c in classes], "images": images}, indent=1))
    (folder / "HOW_TO.txt").write_text(STEPS.format(folder=folder))
    return folder


def _read_xml(path, max_mb):
    """The XML text of an exported task, from the plain file or from CVAT's zip."""
    limit, path = int(max_mb * 1e6), Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            found = [i for i in archive.infolist() if Path(i.filename).name == "annotations.xml"]
            if len(found) != 1:
                raise ValueError(f"{path.name} must hold exactly one annotations.xml")
            with archive.open(found[0]) as file:
                data = file.read(limit + 1)
    else:
        with path.open("rb") as file:
            data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"the XML in {path.name} is larger than {max_mb} MB")
    return data


def _parse(data):
    def refuse(*_):
        raise ValueError("the XML has a DOCTYPE, which CVAT never writes")

    check = expat.ParserCreate()
    check.StartDoctypeDeclHandler = refuse  # entity definitions can exhaust memory
    try:
        check.Parse(data, True)
        return ET.fromstring(data)
    except (expat.ExpatError, ET.ParseError) as error:
        raise ValueError(f"not valid XML: {error}") from error


def _read_box(element, where, classes, width, height):
    label = element.get("label")
    if label not in classes:
        raise ValueError(f"{where}: class {label!r} is not in the class list {classes}")
    try:
        box = {side: float(element.get(key, "")) for key, side in SIDES.items()}
        rotation = float(element.get("rotation", 0))
    except ValueError:
        raise ValueError(f"{where}: a box has unreadable coordinates") from None
    if rotation:
        raise ValueError(f"{where}: rotated boxes are not supported")
    if not all(map(math.isfinite, box.values())):
        raise ValueError(f"{where}: a box has unreadable coordinates")
    box = _clip(box, {"width": width, "height": height})
    if box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
        raise ValueError(f"{where}: a box is empty or outside its image, check its coordinates")
    given = next((e.text for e in element.iter("attribute") if e.get("name") == ID), None)
    return {**box, "class_name": label, "claims": (given or "").strip()}


def _read_images(root, manifest, frames):
    """Boxes per image name, after checking that the file belongs to this export."""
    if root.tag != "annotations":
        raise ValueError("this is not a CVAT annotation file")
    if root.find("track") is not None:
        raise ValueError('the file holds tracks (<track>); export it as "CVAT for images 1.1"')
    ours = {key for image in manifest["images"].values() for key in image["labels"]}
    found = {}
    for image in root.findall("image"):
        name = Path(image.get("name", "")).name
        if name not in manifest["images"] or name in found:
            raise ValueError(f"image {name!r} is not part of this review, or comes twice")
        frame = frames[manifest["images"][name]["frame_id"]]
        other = {e.tag for e in image} - {"box", "tag"}
        if other:
            raise ValueError(f"{name}: only boxes can be imported, found {sorted(other)}")
        found[name] = [_read_box(e, name, manifest["classes"], frame["width"], frame["height"])
                       for e in image.findall("box")]
        unknown = {b["claims"] for b in found[name]} - ours - {""}
        if unknown:
            raise ValueError(f"{name}: {ID} {sorted(unknown)} is not from this review")
    if not found:
        raise ValueError("the file holds no images")
    return found


def _as_box(a, frame):
    return Box(*_clip(a, frame).values(), 0.0, a["class_name"])


def _decide(boxes, shown, hidden, frame, settings):
    """Yield (kind, box, label it replaces) for one image.

    `shown` are the labels the person saw, `hidden` the others in the same frame.
    """
    left = list(boxes)
    for old in shown:
        claims = [b for b in left if b["claims"] == old["annotation_id"]]
        if not claims:
            yield "rejected", old, old
            continue
        # A copied box carries the same id; the one closest to the original stands for it.
        best = max(claims, key=lambda b: (iou(_as_box(b, frame), _as_box(old, frame)),
                                          b["class_name"] == old["class_name"]))
        left = [b for b in left if b is not best]
        was = _clip(old, frame)
        same = best["class_name"] == old["class_name"] and all(
            abs(best[side] - was[side]) <= settings["same_pixels"] for side in was)
        yield ("confirmed", old, old) if same else ("corrected", best, old)
    free = list(hidden)
    for new in left:
        over = max((h for h in free if h["class_name"] == new["class_name"]),
                   key=lambda h: iou(_as_box(h, frame), _as_box(new, frame)), default=None)
        if over and iou(_as_box(over, frame), _as_box(new, frame)) >= settings["replace_iou"]:
            free = [h for h in free if h is not over]
            yield "corrected", new, over
        else:
            yield "added", new, None


def _earlier_import(store, manifest):
    """The import of this same export that is in force, if any. Refuses when others rely on it."""
    active = active_reviews(store, manifest["track_run_id"])
    ids = {run["run_id"] for run in active}
    if not set(manifest["reviews"]) <= ids:
        raise ValueError("this review was exported from labels that have been replaced since; "
                         "export it again")
    earlier = next((r for r in active if r["settings"]["export_id"] == manifest["export_id"]),
                   None)
    if earlier and any(earlier["run_id"] in run["input_runs"] for run in active):
        raise ValueError("a later review builds on the first import of this one, so it can no "
                         "longer be replaced; export a new review instead")
    return earlier


def _labels_before(store, manifest, earlier):
    """The labels as they were when the review was exported, by frame."""
    labels, _ = current_labels(store, manifest["track_run_id"])
    if earlier:
        ours = {a["annotation_id"]: a for a in store.annotations(earlier["run_id"])}
        labels = [a for a in labels if a["annotation_id"] not in ours]
        labels += [store.one("annotations", annotation_id=a["parent_id"])
                   for a in ours.values() if a["parent_id"]]
    by_frame = defaultdict(dict)
    for a in labels:
        by_frame[a["frame_id"]][a["annotation_id"]] = a
    return by_frame


def import_review(store, folder, source, settings):
    """Store the decisions in a corrected CVAT file, and return the review run."""
    manifest = json.loads((Path(folder) / "review.json").read_text())
    data = _read_xml(source, settings["max_file_mb"])
    recording_id, track_run_id = manifest["recording_id"], manifest["track_run_id"]
    frames = {f["frame_id"]: f for f in store.frames(recording_id)}
    images = _read_images(_parse(data), manifest, frames)
    earlier = _earlier_import(store, manifest)
    digest = hashlib.sha256(data).hexdigest()
    if earlier and earlier["settings"]["file_sha256"] == digest:
        return {**earlier, "from_cache": True}
    before = _labels_before(store, manifest, earlier)

    def work(run_id):
        rows, by_status = [], defaultdict(Counter)
        for name, boxes in images.items():
            entry = manifest["images"][name]
            frame_id, labels = entry["frame_id"], before[entry["frame_id"]]
            gone = set(entry["labels"]) - set(labels)
            if gone:
                raise ValueError(f"{name}: labels {sorted(gone)} have been replaced since the "
                                 "export; export a new review")
            shown = [labels[key] for key in entry["labels"]]
            hidden = [a for key, a in labels.items() if key not in entry["labels"]]
            for kind, box, old in _decide(boxes, shown, hidden, frames[frame_id], settings):
                if old and old["annotation_id"] in entry["labels"]:
                    by_status[entry["labels"][old["annotation_id"]]][kind] += 1
                rows.append({
                    "annotation_id": new_id("rvw"), "frame_id": frame_id,
                    "recording_id": recording_id, "run_id": run_id, "kind": REVIEW + kind,
                    "parent_id": old and old["annotation_id"], "class_name": box["class_name"],
                    "track_id": old and old["track_id"],
                    **{side: box[side] for side in SIDES.values()}})
        kinds = Counter(r["kind"].removeprefix(REVIEW) for r in rows)
        results = ("confirmed", "corrected", "rejected")
        return rows, {
            **{k: kinds[k] for k in (*results, "added")}, "images": len(images),
            "images_missing": len(manifest["images"]) - len(images),
            "by_status": {s: {k: c[k] for k in results} for s, c in by_status.items()}}

    return run_stage(
        store, "review", recording_id, work, model="person (CVAT)",
        settings={"export_id": manifest["export_id"], "file_sha256": digest,
                  "check_run_id": manifest["check_run_id"],
                  "same_pixels": settings["same_pixels"], "replace_iou": settings["replace_iou"],
                  "replaces": earlier and earlier["run_id"], "logic_version": REVIEW_LOGIC},
        input_runs=[track_run_id, *manifest["reviews"]])
