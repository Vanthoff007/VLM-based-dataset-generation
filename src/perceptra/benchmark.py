"""Outside labelled sets as recordings with ground truth, and scores against them.

Each reader gives clips: pictures with a time and the objects a person marked. An object whose
class is None is there but has no class of ours, so what is found on it is neither right nor wrong.
"""

import csv
import hashlib
import io
import json
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from perceptra.evaluate import _simulated_truth
from perceptra.ingest import make_recording_id
from perceptra.runs import run_stage
from perceptra.scorecheck import score_labels, variants
from perceptra.store import new_id

CLASSES = ("person", "car", "van", "truck", "bus", "motorcycle", "bicycle")
AUAIR = {"Human": "person", "Car": "car", "Truck": "truck", "Van": "van",
         "Motorbike": "motorcycle", "Bicycle": "bicycle", "Bus": "bus", "Trailer": None}
DRASHTI = {"Sedan": "car", "SUV": "car", "Van": "van", "Bus": "bus", "MotorCycle": "motorcycle",
           "Truck": "truck", "Container": "truck", "Tanker": "truck", "Tipper": "truck",
           "Mixer": "truck", "Trailer": "truck",  # a whole lorry with its trailer
           "PickUp": None, "AutoRicksaw": None, "Auto3WCargo": None}
UDACITY = {"car": "car", "truck": "truck", "pedestrian": "person", "biker": None,
           "trafficLight": "not an object of ours"}
NS = 10**9
MS = 10**6


def _ours(name, table):
    if name not in table:
        raise ValueError(f"the set has a class {name!r} that is in no table here")
    return table[name]


def _middle(rows, count):
    start = max(0, (len(rows) - count) // 2)
    return rows[start:start + count]


def _zip_picture(path, name):
    def read():
        with zipfile.ZipFile(path) as z:
            return z.read(name)
    return read


def _auair_time(row):
    t = row["time"]
    return round((t["min"] * 60_000 + t["sec"] * 1000 + t["ms"]) * MS)


def read_auair(marks, pictures, count):
    """The middle `count` labelled frames of each recording."""
    with zipfile.ZipFile(marks) as z:
        data = json.loads(z.read("annotations.json"))
    groups = defaultdict(list)
    for row in data["annotations"]:
        groups[row["image_name"].split("_")[1]].append(row)
    clips = []
    for day, rows in sorted(groups.items()):
        rows = _middle(sorted(rows, key=lambda r: r["image_name"]), count)
        start = _auair_time(rows[0])
        clips.append({"name": f"auair_{day}", "source": "AU-AIR", "view": "high-angle", "frames": [{
            "timestamp_ns": _auair_time(r) - start,
            "picture": _zip_picture(pictures, f"images/{r['image_name']}"),
            "objects": [{"class_name": _ours(data["categories"][b["class"]], AUAIR),
                         "box": (b["left"], b["top"], b["left"] + b["width"],
                                 b["top"] + b["height"])} for b in r["bbox"]],
        } for r in rows]})
    return clips


def _drashti_objects(text):
    objects = []
    for line in text.splitlines()[1:]:  # the first line is the flight height
        parts = line.split()
        xs, ys = [list(map(int, parts[i:8:2])) for i in (0, 1)]
        objects.append({"class_name": _ours(parts[8], DRASHTI),
                        "box": (min(xs), min(ys), max(xs), max(ys))})
    return objects


def read_drashti(marks, folder):
    """Single pictures, not a video: every picture in the folder that has labels."""
    with zipfile.ZipFile(marks) as z:
        texts = {Path(n).stem: z.read(n).decode() for n in z.namelist() if n.endswith(".txt")}
    return {"name": "drashti", "source": "DRASHTI-HaOBB", "view": "top-down", "frames": [
        {"timestamp_ns": i * NS, "picture": path.read_bytes,
         "objects": _drashti_objects(texts[path.stem])}
        for i, path in enumerate(sorted(Path(folder).glob("*.jpg")))]}


def _udacity_objects(text):
    objects = defaultdict(list)
    for row in csv.reader(io.StringIO(text), delimiter=" "):
        name = _ours(row[6], UDACITY)
        if name is None or name in CLASSES:
            objects[row[0]].append({"class_name": name, "box": tuple(map(int, row[1:5]))})
    return objects


def _in_archive(path, wanted):
    with tarfile.open(path, "r|gz") as tar:  # one pass: packed files cannot be jumped around in
        return {Path(m.name).name: tar.extractfile(m).read()
                for m in tar if m.isfile() and wanted(Path(m.name).name)}


def read_udacity(path, clips, count):
    """Runs of `count` frames in a row, from the middle of equal parts of the drive."""
    names = []

    def listed(name):
        if name.endswith(".jpg"):
            names.append(name)
        return name == "labels.csv"

    objects = _udacity_objects(_in_archive(path, listed)["labels.csv"].decode())
    names.sort()
    part = len(names) // clips
    chosen = [_middle(names[i * part:(i + 1) * part], count) for i in range(clips)]
    wanted = {n for run in chosen for n in run}
    data = _in_archive(path, wanted.__contains__)
    return [{"name": f"udacity_{i}", "source": "Udacity", "view": "eye-level", "frames": [
        {"timestamp_ns": int(Path(n).stem) - int(Path(run[0]).stem),
         "picture": lambda n=n: data[n], "objects": objects[n]} for n in run]}
        for i, run in enumerate(chosen)]


def _decoded(clip):
    """Every picture of a clip, and one hash of them all."""
    digest, pictures = hashlib.sha256(clip["name"].encode()), []
    for i, frame in enumerate(clip["frames"]):
        data = frame["picture"]()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"{clip['name']}: picture {i} cannot be read")
        digest.update(data)
        pictures.append((data, image.shape[1::-1]))
    return digest.hexdigest(), pictures


def _truth_rows(clip, sizes, recording_id, run_id):
    rows = []
    for i, (frame, (width, height)) in enumerate(zip(clip["frames"], sizes, strict=True)):
        for thing in frame["objects"]:
            x1, y1, x2, y2 = thing["box"]
            box = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            name = thing["class_name"]
            rows += [{
                "annotation_id": new_id("gt"), "frame_id": f"{recording_id}_{i:06d}",
                "recording_id": recording_id, "run_id": run_id, "class_name": n,
                "kind": "ground_truth" if name else "ground_truth_small",
                **dict(zip(("x1", "y1", "x2", "y2"), map(float, box), strict=True)),
            } for n in ([name] if name else CLASSES)]
    return rows


def store_clip(store, work, clip):
    """Store one clip as a recording with ground truth. Returns its id; twice changes nothing."""
    digest, pictures = _decoded(clip)
    recording_id = make_recording_id(digest, clip["view"], None)
    sizes = [size for _, size in pictures]
    if not store.rows("recordings", recording_id=recording_id):
        folder = Path("frames") / recording_id
        (Path(work) / folder).mkdir(parents=True, exist_ok=True)
        frames = []
        for i, (data, (width, height)) in enumerate(pictures):
            path = folder / f"{i:06d}.jpg"
            (Path(work) / path).write_bytes(data)
            frames.append({
                "frame_id": f"{recording_id}_{i:06d}", "recording_id": recording_id,
                "frame_index": i, "timestamp_ns": clip["frames"][i]["timestamp_ns"],
                "sampled": True, "image_path": path.as_posix(), "width": width, "height": height})
        store.append("frames", frames)
        store.append("recordings", [{
            "recording_id": recording_id, "file_name": clip["name"], "file_sha256": digest,
            "source": clip["source"], "simulated": False, "view": clip["view"],
            "width": sizes[0][0], "height": sizes[0][1], "rotation_cw": 0,
            "duration_s": clip["frames"][-1]["timestamp_ns"] / NS, "frame_count": len(frames)}])
    run_stage(store, "ground_truth", recording_id,
              lambda run_id: (_truth_rows(clip, sizes, recording_id, run_id), {}),
              model="outside-labels", settings={})
    return recording_id


def score_arm(store, labels, classes, threshold, *, checks=None, same=None, same_iou=0.5):
    """Scores over several recordings as one, for the classes that the set has labels for.

    `labels` holds the labels per recording; `checks` the status per label and the suggested class
    per track, where the class check has run. `same` maps classes to be counted as another one.
    """
    same, truth = same or {}, {}
    kept = defaultdict(list)
    for recording_id, rows in labels.items():
        for frame_id, objects in _simulated_truth(store, recording_id).items():
            truth[frame_id] = [{**o, "class_name": same.get(o["class_name"], o["class_name"])}
                               for o in objects if o["class_name"] in classes]
        check = (checks or {}).get(recording_id, {"status": {}, "suggested": {}})
        for name, rows_then in variants(rows, check["status"], check["suggested"],
                                        same_iou).items():
            kept[name] += rows_then
    mapping = {c: same.get(c, c) for c in classes}
    return {name: score_labels(truth, rows, mapping, threshold) for name, rows in kept.items()
            if checks or name == "before"}
