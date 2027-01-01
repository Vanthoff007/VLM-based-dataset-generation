"""Detection stage: full frames, or overlapping tiles plus one full pass."""

import logging
import time

from perceptra.store import new_id
from perceptra.tiling import make_tiles, merge_boxes, to_frame

log = logging.getLogger("perceptra")
PROGRESS_SECONDS = 30


def detect_frame(detector, image, prompts, tiles):
    """Boxes for one frame. Passes run one at a time to keep GPU memory low."""
    h, w = image.shape[:2]
    boxes = list(detector.detect([image], prompts)[0])
    for tile in tiles:
        x1, y1, x2, y2 = tile
        for box in detector.detect([image[y1:y2, x1:x2]], prompts)[0]:
            boxes.append(to_frame(box, tile, w, h))
    return merge_boxes(boxes)


def detect_recording(detector, frames, read, classes, settings, run_id):
    prompts = [c.get("prompt", c["name"]) for c in classes]
    name_of = dict(zip(prompts, (c["name"] for c in classes), strict=True))
    tiles = []
    if settings["mode"] == "tiled" and frames:
        size = (frames[0]["width"], frames[0]["height"])
        tiles = make_tiles(*size, settings["tile_size"], settings["tile_overlap"])
        if tiles == [(0, 0, *size)]:
            tiles = []  # one tile would only repeat the full pass
    rows, started = [], time.monotonic()
    reported = started
    for done, frame in enumerate(frames):
        now = time.monotonic()
        if done and now - reported >= PROGRESS_SECONDS:
            reported, each = now, (now - started) / done
            log.info("detect: %d of %d frames, %.1f s per frame, about %.0f min left",
                     done, len(frames), each, each * (len(frames) - done) / 60)
        for box in detect_frame(detector, read(frame), prompts, tiles):
            rows.append({
                "annotation_id": new_id("det"), "frame_id": frame["frame_id"],
                "recording_id": frame["recording_id"], "run_id": run_id, "kind": "detection",
                "class_name": name_of[box.label], "score": box.score, "pass_name": box.pass_name,
                "model": settings.get("weights", settings["model"]),
                "x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2,
            })
    return rows, {"frames": len(frames), "passes_per_frame": len(tiles) + 1,
                  "detections": len(rows)}
