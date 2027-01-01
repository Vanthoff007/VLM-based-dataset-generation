"""Tracking stage: BoT-SORT with camera motion compensation, one class at a time, then clean-up."""

from collections import Counter, defaultdict

import numpy as np
import supervision as sv

from perceptra.store import new_id

# Raise this when the rules below change, so that stored results are not reused.
TRACK_LOGIC = 2


def link(frames, settings):
    """Identity per detection id. `frames` yields (seconds, image, detections)."""
    from trackers import BoTSORTTracker

    # With timestamps given, the tracker counts lost time in seconds: buffer / 30.
    tracker = BoTSORTTracker(
        lost_track_buffer=round(settings["lost_seconds"] * 30), frame_rate=30.0,
        track_activation_threshold=settings["new_track"],
        high_conf_det_threshold=settings["high"],
        minimum_consecutive_frames=1,  # short tracks are removed afterwards, and counted
        minimum_iou_threshold_first_assoc=settings["first_iou"],
        minimum_iou_threshold_second_assoc=settings["second_iou"],
        minimum_iou_threshold_unconfirmed_assoc=settings["first_iou"],
        enable_cmc=settings["camera_motion"] is not None,
        cmc_method=settings["camera_motion"] or "sparseOptFlow",
    )
    identity = {}
    for seconds, image, detections in frames:
        boxes = np.array([d["box"] for d in detections], np.float32).reshape(-1, 4)
        found = tracker.update(
            sv.Detections(
                xyxy=boxes,
                confidence=np.array([d["score"] for d in detections], np.float32),
                class_id=np.arange(len(detections)),  # carries the row number through
            ),
            frame=image, timestamp=seconds,
        )
        if len(found):
            for row, track in zip(found.class_id, found.tracker_id, strict=True):
                if track >= 0:
                    identity[detections[row]["annotation_id"]] = int(track)
    return identity


def clean_tracks(detections, identity, min_length):
    """Drop untracked boxes and very short tracks, and count both."""
    length = Counter(identity[d["annotation_id"]] for d in detections
                     if d["annotation_id"] in identity)
    kept, dropped = [], {"untracked": 0, "short_tracks": 0}
    for d in detections:
        track = identity.get(d["annotation_id"])
        if track is None:
            dropped["untracked"] += 1
        elif length[track] < min_length:
            dropped["short_tracks"] += 1
        else:
            kept.append({**d, "track_id": track})
    return kept, dropped


def link_by_class(frames, detections, read, settings):
    """Link each class on its own, so a helmet can never continue as a bicycle."""
    by_class = defaultdict(lambda: defaultdict(list))
    for d in detections:
        box = (d["x1"], d["y1"], d["x2"], d["y2"])
        by_class[d["class_name"]][d["frame_id"]].append({**d, "box": box})
    start = frames[0]["timestamp_ns"] if frames else None

    def steps(by_frame):
        for f in frames:
            known = f["timestamp_ns"] is not None and start is not None
            seconds = (f["timestamp_ns"] - start) / 1e9 if known else None
            yield seconds, read(f), by_frame[f["frame_id"]]

    identity, numbers = {}, {}
    for name in sorted(by_class):
        limits = {**settings, **settings.get("by_class", {}).get(name, {})}
        for annotation_id, track in link(steps(by_class[name]), limits).items():
            identity[annotation_id] = numbers.setdefault((name, track), len(numbers))
    return identity


def track_recording(frames, detections, read, settings, run_id):
    identity = link_by_class(frames, detections, read, settings)
    kept, dropped = clean_tracks(detections, identity, settings["min_length"])
    rows = [
        {
            "annotation_id": new_id("trk"), "parent_id": d["annotation_id"], "run_id": run_id,
            "kind": "track",
            **{k: d[k] for k in ("frame_id", "recording_id", "class_name", "score", "track_id",
                                 "pass_name", "x1", "y1", "x2", "y2")},
            "model": d.get("model"),
        }
        for d in kept
    ]
    return rows, {"tracks": len({r["track_id"] for r in rows}), "labels": len(rows), **dropped}
