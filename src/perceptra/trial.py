"""Does training on our labels work as well as training on exact ones?

The same small detector is trained on the first part of each simulated clip, with one set of
labels or the other, and scored on exact labels of the last part. The scene is the same in both
parts, so this says nothing about a scene the detector has not seen.
"""

import json
from pathlib import Path

from perceptra.detect import detect_frame
from perceptra.evaluate import _simulated_truth, load_mapping, score, truth_run
from perceptra.labels import current_labels
from perceptra.samples import stored_samples, time_blocks
from perceptra.thin import choose_frames
from perceptra.tiling import make_tiles

SOURCES = ("ours", "passed", "exact")  # labels; those the quality checks pass; the ground truth


def _limit(pipe):
    return pipe.cfg["airsim"]["min_object_pixels"]


def _names(truth):
    return sorted({o["class_name"] for f in truth.values() for o in f if not o["small"]})


def _labels(pipe, recording_id, source, mapping_path, names):
    """The labels to train on, and how their classes map to those of the ground truth."""
    if source == "exact":
        run = truth_run(pipe.store, recording_id, _limit(pipe))
        return [a for a in pipe.store.annotations(run["run_id"])
                if a["kind"] == "ground_truth"], {n: n for n in names}
    track_run_id = pipe._track_run(recording_id)["run_id"]
    labels, _ = current_labels(pipe.store, track_run_id)
    if source == "passed":
        checks = pipe.store.checks(pipe.check(recording_id, track_run_id)["run_id"])
        passed = {i for i, c in checks.items() if c["status"] == "passed"}
        labels = [a for a in labels if a["annotation_id"] in passed]
    return labels, load_mapping(mapping_path, sorted({a["class_name"] for a in labels}), names)[0]


def training_samples(pipe, recordings, source, mapping_path, thin=False):
    """Samples from the first part of each clip, all classes of the ground truth, and counts."""
    if source not in SOURCES:
        raise ValueError(f"unknown labels {source!r}; use one of {', '.join(SOURCES)}")
    settings, truths = pipe.cfg["train"], {}
    for recording_id in recordings:
        truths[recording_id] = _simulated_truth(pipe.store, recording_id, _limit(pipe))
        if not truths[recording_id]:
            raise ValueError(f"{recording_id} has no simulated ground truth")
    names = sorted({n for truth in truths.values() for n in _names(truth)})
    samples, frames_used = [], {}
    for recording_id in recordings:
        frames, _ = time_blocks(pipe.store.frames(recording_id, sampled_only=True),
                                settings["train_share"], settings["gap_share"])
        labels, mapping = _labels(pipe, recording_id, source, mapping_path, names)
        if thin:
            here = {f["frame_id"] for f in frames}
            ids, _ = choose_frames(frames, [a for a in labels if a["frame_id"] in here], pipe.read,
                                   {**pipe.cfg["export"]["thin"], "val_fraction": 0.0})
            frames = [f for f in frames if f["frame_id"] in set(ids)]
        frames_used[recording_id] = len(frames)
        samples += stored_samples(frames, labels, pipe.work, mapping)
    return samples, names, frames_used


def _found(detector, image, names, settings):
    h, w = image.shape[:2]
    tiles = make_tiles(w, h, settings["tile_size"], settings["tile_overlap"])
    return [{"class_name": b.label, "box": (b.x1, b.y1, b.x2, b.y2), "score": b.score,
             "track_id": None} for b in detect_frame(detector, image, names, tiles)]


def score_held_out(pipe, detector, names, recordings):
    """Results per clip on the exact labels of its last part, before any tracking."""
    settings, threshold = pipe.cfg["train"], pipe.cfg["eval"]["iou"]
    report = []
    for recording_id in recordings:
        truth = _simulated_truth(pipe.store, recording_id, _limit(pipe))
        _, frames = time_blocks(pipe.store.frames(recording_id, sampled_only=True),
                                settings["train_share"], settings["gap_share"])
        pairs = [(truth[f["frame_id"]], _found(detector, pipe.read(f), names, pipe.cfg["detect"]))
                 for f in frames]
        sure = [(t, [p for p in found if p["score"] >= settings["report_score"]])
                for t, found in pairs]
        full, at_score = score(pairs, threshold), score(sure, threshold)
        classes = {n: {**{k: at_score.get(n, r)[k] for k in ("truth", "precision", "recall")},
                       "ap50": r["ap50"]} for n, r in full.items() if r["truth"]}
        report.append({
            "recording_id": recording_id, "frames": len(frames), "classes": classes,
            "view": pipe.store.one("recordings", recording_id=recording_id)["view"],
            "mean_ap50": sum(r["ap50"] for r in classes.values()) / len(classes)})
    return report


def write_report(folder, report):
    Path(folder, "scores.json").write_text(json.dumps(report, indent=1))


def format_scores(report):
    def cell(value):
        return "n/a" if value is None else f"{value:.2f}"

    lines = []
    for r in report:
        lines.append(f"view: {r['view']}, held-out frames: {r['frames']}, "
                     f"mean AP50 {r['mean_ap50']:.3f}")
        lines.append(f"{'class':<14}{'truth':>7}{'prec':>8}{'recall':>8}{'AP50':>8}")
        lines += [f"{n:<14}{c['truth']:>7}{cell(c['precision']):>8}{cell(c['recall']):>8}"
                  f"{cell(c['ap50']):>8}" for n, c in r["classes"].items()]
        lines.append("")
    return "\n".join(lines)
