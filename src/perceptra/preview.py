"""Draw labels onto the frames and write a preview video with the original timing."""

import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av
import cv2

PALETTE = ((75, 25, 230), (75, 180, 60), (25, 225, 255), (200, 130, 0), (48, 130, 245),
           (180, 30, 145), (240, 240, 70), (230, 50, 240), (60, 245, 210), (190, 190, 250))


def draw(image, annotations, colour_of):
    image = image.copy()
    size = max(0.4, image.shape[0] / 1800)
    for a in annotations:
        colour = colour_of[a["class_name"]]
        x1, y1, x2, y2 = (round(a[k]) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        # An object that a person added has no track number.
        text = " ".join(str(v) for v in (a["class_name"], a["track_id"]) if v is not None)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        top = max(y1, h + 4)
        cv2.rectangle(image, (x1, top - h - 4), (x1 + w + 2, top), colour, -1)
        cv2.putText(image, text, (x1 + 1, top - 3), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1,
                    cv2.LINE_AA)
    return image


def write_preview(path, frames, annotations, read, class_names, fallback_fps=10):
    """WebM with VP9. Frames without a known timestamp are shown at a fixed rate."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    colour_of = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(class_names)}
    by_frame = defaultdict(list)
    for a in annotations:
        by_frame[a["frame_id"]].append(a)
    known = all(f["timestamp_ns"] is not None for f in frames)
    partial = path.with_name(f".{path.name}.partial")
    with av.open(str(partial), "w", format="webm") as out:
        stream = out.add_stream("libvpx-vp9", rate=30)
        width, height = (frames[0][k] // 2 * 2 for k in ("width", "height"))
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base = stream.time_base = Fraction(1, 1000)
        codec.options = {"crf": "32", "b": "0", "deadline": "realtime", "cpu-used": "7",
                         "row-mt": "1"}
        last = -1
        for i, f in enumerate(frames):
            image = draw(read(f), by_frame[f["frame_id"]], colour_of)
            frame = av.VideoFrame.from_ndarray(image[:height, :width], "bgr24")
            ms = (f["timestamp_ns"] - frames[0]["timestamp_ns"]) // 1_000_000 if known \
                else i * 1000 // fallback_fps
            last = frame.pts = max(ms, last + 1)
            frame.time_base = Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    os.replace(partial, path)
    return path
