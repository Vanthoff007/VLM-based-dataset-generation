"""Import an AirSim recording folder, with exact ground truth from its segmentation images.

Two layouts are known: the one AirSim's own recorder writes (airsim_rec.txt), and numbered
frames in rgb/ and seg/ with camera.csv and objects.json.

Only scene images are copied into the work folder that models read from. Segmentation
images and the object lists are used here, for ground truth, and nowhere else.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from perceptra.ingest import NS, make_recording_id, sample_indices
from perceptra.runs import run_stage
from perceptra.store import new_id

VIEW_OF_SHOT = {"phone": "eye-level", "drone_high": "high-angle", "drone_top": "top-down"}
SCENE, SEGMENTATION = 0, 5
IMAGE_NAME = re.compile(r"img_(?P<camera>[^/\\]*)_(?P<type>\d+)_\d+\.png")
COLUMNS = ("VehicleName", "TimeStamp", "POS_X", "POS_Y", "POS_Z",
           "Q_W", "Q_X", "Q_Y", "Q_Z", "ImageFile")
MS = NS // 1000
CAMERA_COLUMNS = ("frame", "scenario_time_s", "x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg")
# Median camera pitch in degrees: at or below the first is top-down, the second high-angle.
TOP_DOWN_PITCH, HIGH_ANGLE_PITCH = -75, -20
# Raise this when the way ground truth is read changes, so that stored results are not reused.
TRUTH_LOGIC = 1


def _is_numbered(folder):
    return all((folder / name).exists() for name in ("objects.json", "camera.csv", "rgb", "seg"))


def is_airsim_folder(path):
    return (Path(path) / "airsim_rec.txt").is_file() or _is_numbered(Path(path))


def rle_encode(mask):
    """COCO uncompressed run lengths: column by column, starting with a run of zeros."""
    flat = np.asarray(mask, bool).flatten(order="F")
    edges = np.flatnonzero(np.diff(flat)) + 1
    counts = np.diff(np.concatenate(([0], edges, [flat.size]))).tolist()
    return {"size": list(mask.shape), "counts": [0, *counts] if flat[0] else counts}


def rle_decode(rle):
    values = np.arange(len(rle["counts"])) % 2 == 1
    return np.repeat(values, rle["counts"]).reshape(rle["size"], order="F")


def _read_json(folder, name):
    try:
        return json.loads((folder / name).read_text())
    except FileNotFoundError as error:
        raise ValueError(f"{folder.name} has no {name}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{folder.name}/{name} is not valid JSON: {error}") from error


def _read_labels(folder):
    if _is_numbered(folder):
        name, key = "objects.json", "colour_rgb"
    else:
        name, key = "labels.json", "rgb"
    data = _read_json(folder, name)
    background = data["background"][key] if _is_numbered(folder) else data["background_rgb"]
    by_colour, ids = {}, set()
    for item in data["objects"]:
        colour = tuple(int(v) for v in item[key])
        if colour in by_colour:
            raise ValueError(f"{name} gives two objects the same colour {colour}")
        if item["id"] in ids:
            raise ValueError(f"{name} uses object id {item['id']} twice")
        ids.add(item["id"])
        by_colour[colour] = item
    background = tuple(int(v) for v in background)
    if background in by_colour:
        raise ValueError(f"{name} uses the background colour {background} for an object")
    return by_colour, background


def _image_names(cell, line):
    names = {}
    for name in cell.split(";"):
        match = IMAGE_NAME.fullmatch(name.strip())
        if not match:
            raise ValueError(f"airsim_rec.txt line {line}: unexpected image name {name!r}")
        names[int(match["type"])] = (name.strip(), match["camera"])
    for kind, what in ((SCENE, "scene"), (SEGMENTATION, "segmentation")):
        if kind not in names:
            raise ValueError(f"airsim_rec.txt line {line} has no {what} image")
    return names


def _read_rows(folder):
    lines = (folder / "airsim_rec.txt").read_text().splitlines()
    header = lines[0].split("\t") if lines else []
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ValueError(f"airsim_rec.txt has no columns {missing}")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        cells = line.split("\t")
        if len(cells) != len(header):
            raise ValueError(f"airsim_rec.txt line {number} has {len(cells)} columns, "
                             f"expected {len(header)}")
        row = dict(zip(header, cells, strict=True))
        names = _image_names(row["ImageFile"], number)
        rows.append({
            "timestamp_ns": int(row["TimeStamp"]) * MS,
            "scene": f"images/{names[SCENE][0]}",
            "segmentation": f"images/{names[SEGMENTATION][0]}",
            "metadata": {
                "timestamp_ms": int(row["TimeStamp"]), "camera": names[SCENE][1],
                "vehicle": row["VehicleName"],
                "position": [float(row[f"POS_{a}"]) for a in "XYZ"],
                "orientation_wxyz": [float(row[f"Q_{a}"]) for a in "WXYZ"],
            },
        })
    if not rows:
        raise ValueError("airsim_rec.txt lists no frames")
    if len({r["metadata"]["camera"] for r in rows}) > 1:
        raise ValueError("this folder mixes several cameras or vehicles; record one per folder")
    if any(b["timestamp_ns"] < a["timestamp_ns"] for a, b in pairwise(rows)):
        raise ValueError("airsim_rec.txt timestamps go backwards")
    return rows


def _read_numbered_rows(folder):
    """Frames of the rgb/ and seg/ layout, timed by the scenario clock in camera.csv."""
    with (folder / "camera.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        missing = [c for c in CAMERA_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"camera.csv has no columns {missing}")
        try:
            poses = [{c: float(row[c]) for c in CAMERA_COLUMNS} for row in reader]
        except (TypeError, ValueError) as error:
            raise ValueError(f"camera.csv has an unreadable number: {error}") from error
    if not poses:
        raise ValueError("camera.csv lists no frames")
    rows = [{
        "timestamp_ns": round(p["scenario_time_s"] * NS),
        "scene": f"rgb/{int(p['frame']):06d}.png", "segmentation": f"seg/{int(p['frame']):06d}.png",
        "metadata": {c: p[c] for c in CAMERA_COLUMNS[1:]},
    } for p in poses]
    if any(b["timestamp_ns"] <= a["timestamp_ns"] for a, b in pairwise(rows)):
        raise ValueError("camera.csv times do not increase from frame to frame")
    return rows


def _view_of_pitch(rows):
    pitch = float(np.median([r["metadata"]["pitch_deg"] for r in rows]))
    if pitch <= TOP_DOWN_PITCH:
        return "top-down"
    return "high-angle" if pitch <= HIGH_ANGLE_PITCH else "eye-level"


def _read_clip(folder):
    """Frames, view, notes on the clip, and the files that identify its content."""
    if _is_numbered(folder):
        rows = _read_numbered_rows(folder)
        return rows, _view_of_pitch(rows), {"source": "AirSim"}, ["camera.csv", "objects.json"]
    clip = _read_json(folder, "clip.json")
    if clip.get("shot") not in VIEW_OF_SHOT:
        raise ValueError(f"clip.json: shot must be one of {', '.join(VIEW_OF_SHOT)}, "
                         f"not {clip.get('shot')!r}")
    return (_read_rows(folder), VIEW_OF_SHOT[clip["shot"]], clip,
            ["airsim_rec.txt", "labels.json", "clip.json"])


def _read_image(folder, name):
    image = cv2.imread(str(folder / name), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {name}")
    return image


def objects_in_segmentation(seg_rgb, by_colour, background):
    """Visible pixels per object id as (box, mask, pixels), and pixel counts of unknown colours."""
    codes = seg_rgb.astype(np.uint32) @ np.array([65536, 256, 1], np.uint32)
    found, unknown = {}, {}
    for code, pixels in zip(*np.unique(codes, return_counts=True), strict=True):
        colour = (int(code) >> 16, int(code) >> 8 & 255, int(code) & 255)
        if colour == tuple(background):
            continue
        if colour not in by_colour:
            unknown[colour] = int(pixels)
            continue
        mask = codes == code
        ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        box = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        found[by_colour[colour]["id"]] = (box, mask, int(pixels))
    return found, unknown


def _content_hash(folder, rows, tables):
    digest = hashlib.sha256()
    names = tables + [r[k] for r in rows for k in ("scene", "segmentation")]
    for name in names:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"{folder.name} has no {name}")
        digest.update(f"{name}\0{path.stat().st_size}\0".encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _import_frames(folder, rows, clip, view, digest, recording_id, store, work, sample_fps):
    times = [r["timestamp_ns"] for r in rows]
    chosen = set(sample_indices(times, sample_fps))
    target = Path("frames") / recording_id
    (work / target).mkdir(parents=True, exist_ok=True)
    frames, size = [], None
    for i, row in enumerate(rows):
        image_path = None
        if i in chosen:
            image = _read_image(folder, row["scene"])
            size = size or image.shape[1::-1]
            if image.shape[1::-1] != size:
                raise ValueError(f"{row['scene']} differs in size from the first frame")
            image_path = (target / f"{i:06d}.png").as_posix()
            if not cv2.imwrite(str(work / image_path), image):
                raise OSError(f"could not write frame {i}")
        frames.append({
            "frame_id": f"{recording_id}_{i:06d}", "recording_id": recording_id,
            "frame_index": i, "timestamp_ns": times[i], "sampled": i in chosen,
            "image_path": image_path, "width": size[0], "height": size[1],
            "metadata": row["metadata"],
        })
    store.append("frames", frames)
    store.append("recordings", [{
        "recording_id": recording_id, "file_name": folder.name, "file_sha256": digest,
        "source": str(clip.get("source", "AirSim")), "simulated": True, "view": view,
        "width": size[0], "height": size[1], "rotation_cw": 0,
        "duration_s": (times[-1] - times[0]) / NS, "frame_count": len(rows),
        "sample_fps": sample_fps, "metadata": clip,
    }])


def _ground_truth(folder, rows, store, recording_id, min_pixels, run_id):
    by_colour, background = _read_labels(folder)
    objects = {item["id"]: item for item in by_colour.values()}
    annotations = []
    stray_pixels, stray_frames = Counter(), Counter()
    for frame in store.frames(recording_id, sampled_only=True):
        name = rows[frame["frame_index"]]["segmentation"]
        seg = cv2.cvtColor(_read_image(folder, name), cv2.COLOR_BGR2RGB)
        if seg.shape[1::-1] != (frame["width"], frame["height"]):
            raise ValueError(f"{name} is not the same size as its scene image; "
                             "use one resolution for both image types in AirSim")
        found, unknown = objects_in_segmentation(seg, by_colour, background)
        stray_pixels.update(unknown)
        stray_frames.update(unknown.keys())
        for object_id, (box, mask, pixels) in found.items():
            annotations.append({
                "annotation_id": new_id("gt"), "frame_id": frame["frame_id"],
                "recording_id": recording_id, "run_id": run_id,
                # Too few visible pixels to count: scoring ignores whatever is found there.
                "kind": "ground_truth" if pixels >= min_pixels else "ground_truth_small",
                "class_name": objects[object_id]["class"], "track_id": object_id,
                "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]),
                "y2": float(box[3]), "mask": rle_encode(mask),
            })
    stats = {
        "objects": sum(a["kind"] == "ground_truth" for a in annotations),
        "too_small": sum(a["kind"] == "ground_truth_small" for a in annotations),
        "unmatched_colours": [
            {"rgb": list(c), "pixels": n, "frames": stray_frames[c]}
            for c, n in stray_pixels.most_common()
        ],
    }
    return annotations, stats


def import_airsim(folder, store, work, sample_fps, min_pixels):
    """Import one recording folder and its ground truth. Returns the recording id."""
    folder, work = Path(folder), Path(work)
    rows, view, clip, tables = _read_clip(folder)
    _read_labels(folder)  # fail on bad labels before writing anything
    digest = _content_hash(folder, rows, tables)
    recording_id = make_recording_id(digest, view, sample_fps)
    if not store.rows("recordings", recording_id=recording_id):
        _import_frames(folder, rows, clip, view, digest, recording_id, store, work, sample_fps)
    run_stage(
        store, "ground_truth", recording_id,
        lambda run_id: _ground_truth(folder, rows, store, recording_id, min_pixels, run_id),
        model="airsim-segmentation",
        settings={"min_object_pixels": min_pixels, "logic_version": TRUTH_LOGIC},
    )
    return recording_id
