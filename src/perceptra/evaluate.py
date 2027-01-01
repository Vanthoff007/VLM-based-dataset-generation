"""Score labels against hand labels or simulated ground truth. Never invents either."""

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from perceptra.tiling import Box, iou

SIMULATED = "SIMULATED (AirSim ground truth): not real-world accuracy"
REAL = "real video, hand-labelled frames"


def _iou(a, b):
    return iou(Box(*a, 0, ""), Box(*b, 0, ""))


def _match_boxes(truth, predicted, threshold):
    """Greedy by score, as in COCO: returns [(score, is_correct)].

    A box that fits only an object too small to count is left out, neither right nor wrong.
    """
    small = [t for t in truth if t.get("small")]
    truth = [t for t in truth if not t.get("small")]
    free, results = list(range(len(truth))), []
    for p in sorted(predicted, key=lambda p: -p["score"]):
        best = max(free, key=lambda i: _iou(truth[i]["box"], p["box"]), default=None)
        hit = best is not None and _iou(truth[best]["box"], p["box"]) >= threshold
        if hit:
            free.remove(best)
        elif any(_iou(t["box"], p["box"]) >= threshold for t in small):
            continue
        results.append((p["score"], hit))
    return results


def _average_precision(results, total):
    """Area under the precision-recall curve, with precision made non-increasing."""
    points, tp = [], 0
    for n, (_, hit) in enumerate(sorted(results, key=lambda r: -r[0]), start=1):
        tp += hit
        points.append((tp / total, tp / n))
    area, previous, best = 0.0, 0.0, 0.0
    envelope = []
    for recall, precision in reversed(points):
        best = max(best, precision)
        envelope.append((recall, best))
    for recall, precision in reversed(envelope):
        area += (recall - previous) * precision
        previous = recall
    return area


def _count_switches(frames, threshold):
    """Identity switches as in CLEAR MOT: a true object is matched to a new track id."""
    last, switches = {}, 0
    for truth, predicted in frames:
        truth = [t for t in truth if not t.get("small")]
        pairs = [(_iou(t["box"], p["box"]), i, j) for i, t in enumerate(truth)
                 for j, p in enumerate(predicted)]
        # A pairing that continues from earlier wins over a slightly better new one.
        pairs = sorted((p for p in pairs if p[0] >= threshold), reverse=True, key=lambda p: (
            last.get(truth[p[1]]["track_id"]) == predicted[p[2]]["track_id"], p[0]))
        used_truth, used_pred = set(), set()
        for _, i, j in pairs:
            if i in used_truth or j in used_pred:
                continue
            used_truth.add(i)
            used_pred.add(j)
            identity, track = truth[i]["track_id"], predicted[j]["track_id"]
            switches += last.get(identity, track) != track
            last[identity] = track
    return switches


def score(frames, threshold=0.5):
    """Per-class results for [(truth, predicted)] frames in time order."""
    names = sorted({o["class_name"] for pair in frames for side in pair for o in side})
    report = {}
    for name in names:
        mine = [tuple([o for o in side if o["class_name"] == name] for side in pair)
                for pair in frames]
        results = [r for truth, predicted in mine for r in _match_boxes(truth, predicted, threshold)]
        small = sum(bool(t.get("small")) for truth, _ in mine for t in truth)
        total = sum(len(truth) for truth, _ in mine) - small
        tp = sum(hit for _, hit in results)
        has_ids = total and all(t["track_id"] is not None for truth, _ in mine for t in truth)
        report[name] = {
            "truth": total, "small": small, "tp": tp, "fp": len(results) - tp, "fn": total - tp,
            "precision": tp / len(results) if results else None,
            "recall": tp / total if total else None,
            "ap50": _average_precision(results, total) if total else None,
            "id_switches": _count_switches(mine, threshold) if has_ids else None,
        }
    return report


def load_mapping(path, proposed, truth):
    """Read the editable class mapping, first adding any class it does not mention yet."""
    path = Path(path)
    data = (yaml.safe_load(path.read_text()) if path.is_file() else None) or {}
    mapping = dict(data.get("mapping") or {})
    wrong = sorted({v for v in mapping.values() if v is not None and v not in truth})
    if wrong:
        raise ValueError(f"{path.name} maps to {wrong}, but the ground truth has {sorted(truth)}")
    new = {name: name if name in truth else None for name in proposed if name not in mapping}
    if new:
        mapping |= new
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# Proposed class name: ground-truth class name. null means not mapped; such boxes\n"
            "# are listed as unmapped and are not scored.\n"
            f"# Ground-truth classes: {', '.join(sorted(truth))}\n"
            + yaml.safe_dump({"mapping": mapping}, sort_keys=False))
    used = {k: v for k, v in mapping.items() if v is not None and k in proposed}
    return used, sorted(name for name in proposed if mapping.get(name) is None)


def _object(a, name=None):
    return {"class_name": name or a["class_name"], "box": (a["x1"], a["y1"], a["x2"], a["y2"]),
            "track_id": a["track_id"], "score": a["score"]}


def _hand_truth(paths, recording_id):
    """Boxes per reviewed frame of this recording, from COCO files a person has edited."""
    truth, waiting = {}, 0
    for path in paths:
        coco = json.loads(Path(path).read_text())
        names = {c["id"]: c["name"] for c in coco["categories"]}
        frame_of = {}
        for image in coco["images"]:
            frame_id = Path(image["file_name"]).stem
            if not frame_id.startswith(recording_id + "_"):
                continue
            # Labelling tools drop unknown fields, so an absent mark means a person exported it.
            if image.get("reviewed", True):
                frame_of[image["id"]] = frame_id
                truth[frame_id] = []
            else:
                waiting += 1
        for a in coco["annotations"]:
            if a["image_id"] in frame_of:
                x, y, w, h = a["bbox"]
                truth[frame_of[a["image_id"]]].append({
                    "class_name": names[a["category_id"]], "box": (x, y, x + w, y + h),
                    "track_id": None, "score": None})
    if waiting and not truth:
        raise ValueError("no frame in the hand labels is marked as reviewed; draw the boxes and "
                         "set reviewed to true for each finished image")
    return truth


def truth_run(store, recording_id, min_pixels=None):
    """The newest stored ground truth, or None. `min_pixels` asks for the one with that limit."""
    runs = store.rows("runs", stage="ground_truth", recording_id=recording_id)
    fitting = [r for r in runs if min_pixels is None
               or r["settings"]["min_object_pixels"] == min_pixels]
    if runs and not fitting:
        raise LookupError(f"{recording_id} has no stored ground truth for airsim.min_object_pixels"
                          f" = {min_pixels}; run the clip again with these settings")
    return fitting[-1] if fitting else None


def _simulated_truth(store, recording_id, min_pixels=None):
    run = truth_run(store, recording_id, min_pixels)
    if run is None:
        return None
    truth = {f["frame_id"]: [] for f in store.frames(recording_id, sampled_only=True)}
    for a in store.annotations(run["run_id"]):
        truth[a["frame_id"]].append(_object(a) | {"small": a["kind"] == "ground_truth_small"})
    return truth


def evaluate_recordings(store, track_runs, mapping_path, hand_labels=(), threshold=0.5,
                        min_pixels=None):
    """Results per class for each view, with simulated and real video always kept apart.

    `track_runs` are the runs to score, one per recording.
    """
    loaded = []
    for run in track_runs:
        recording_id = run["recording_id"]
        recording = store.one("recordings", recording_id=recording_id)
        truth = _simulated_truth(store, recording_id, min_pixels) if recording["simulated"] \
            else _hand_truth(hand_labels, recording_id)
        if not truth:
            raise ValueError(f"no ground truth for {recording['file_name']}: pick frames and "
                             "label them by hand first")
        loaded.append((recording, truth, run, store.annotations(run["run_id"])))

    truth_names = {o["class_name"] for _, truth, _, _ in loaded for f in truth.values() for o in f}
    proposed = sorted({a["class_name"] for *_, rows in loaded for a in rows})
    mapping, unmapped = load_mapping(mapping_path, proposed, truth_names)

    groups, ignored = defaultdict(lambda: {"frames": [], "runs": []}), Counter()
    for recording, truth, run, rows in loaded:
        predicted = defaultdict(list)
        for a in rows:
            if a["frame_id"] not in truth:
                continue
            if a["class_name"] in mapping:
                predicted[a["frame_id"]].append(_object(a, mapping[a["class_name"]]))
            else:
                ignored[a["class_name"]] += 1
        # Identities are only unique within one recording.
        def own(items, recording_id=recording["recording_id"]):
            return [{**o, "track_id": None if o["track_id"] is None
                     else (recording_id, o["track_id"])} for o in items]

        group = groups[(recording["view"] or "unknown", bool(recording["simulated"]))]
        group["frames"] += [(own(truth[f]), own(predicted[f])) for f in sorted(truth)]
        group["runs"].append(run["run_id"])

    return {
        "iou": threshold, "mapping": mapping, "unmapped_proposed": unmapped,
        "unmapped_boxes": dict(ignored),
        "unmapped_truth": sorted(truth_names - set(mapping.values())),
        "groups": [
            {"view": view, "simulated": simulated, "label": SIMULATED if simulated else REAL,
             "frames": len(g["frames"]), "track_runs": g["runs"],
             "classes": score(g["frames"], threshold)}
            for (view, simulated), g in sorted(groups.items())
        ],
    }


def format_report(report):
    def cell(value):
        return "n/a" if value is None else f"{value:.3f}" if isinstance(value, float) else value

    lines = []
    for g in report["groups"]:
        lines.append(g["label"])
        lines.append(f"view: {g['view']}, frames: {g['frames']}, IoU {report['iou']}")
        lines.append(f"{'class':<20}{'truth':>7}{'TP':>7}{'FP':>7}{'FN':>7}{'prec':>8}{'recall':>8}"
                     f"{'AP50':>8}{'ID sw':>7}")
        for name, r in g["classes"].items():
            lines.append(f"{name:<20}{r['truth']:>7}{r['tp']:>7}{r['fp']:>7}{r['fn']:>7}"
                         f"{cell(r['precision']):>8}{cell(r['recall']):>8}{cell(r['ap50']):>8}"
                         f"{cell(r['id_switches']):>7}")
        lines.append("")
    if report["unmapped_proposed"]:
        lines.append(f"Proposed classes not mapped, not scored: {report['unmapped_proposed']} "
                     f"(boxes: {report['unmapped_boxes']})")
    if report["unmapped_truth"]:
        lines.append(f"Ground-truth classes nothing maps to: {report['unmapped_truth']}")
    return "\n".join(lines)


def pick_frames(store, recording_id, work, out, count, class_names):
    """Copy evenly spaced frames and an empty label file for a person to fill in."""
    if count < 1:
        raise ValueError("pick at least one frame")
    frames = store.frames(recording_id, sampled_only=True)
    # The middle of each of `count` equal parts: spread out, and blind to model output.
    chosen = sorted({int((k + 0.5) * len(frames) / count) for k in range(count)})
    folder = Path(out) / recording_id
    folder.mkdir(parents=True, exist_ok=True)
    label_file = folder / "labels.json"
    if label_file.exists():
        raise FileExistsError(f"{label_file} exists; move it away before picking new frames")
    images = []
    for i in chosen:
        source = Path(work) / frames[i]["image_path"]
        name = f"{frames[i]['frame_id']}{source.suffix}"
        shutil.copyfile(source, folder / name)
        images.append({"id": len(images) + 1, "file_name": name, "width": frames[i]["width"],
                       "height": frames[i]["height"], "reviewed": False,
                       "timestamp_ns": frames[i]["timestamp_ns"]})
    label_file.write_text(json.dumps({
        "images": images, "annotations": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names)],
    }, indent=1))
    return folder
