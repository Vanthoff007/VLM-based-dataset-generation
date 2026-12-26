"""Read ordinary video into frames, keeping real timestamps and applying rotation."""

import hashlib
from pathlib import Path

import av
import cv2
import numpy as np

VIEWS = ("eye-level", "high-angle", "top-down")
JPEG_QUALITY = 95
NS = 1_000_000_000


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_view(view):
    if view is not None and view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; use one of {', '.join(VIEWS)}")
    return view


def make_recording_id(content_hash, view, sample_fps):
    """The same content read with the same settings always gets the same id."""
    text = f"{content_hash}|{view}|{sample_fps}"
    return "rec_" + hashlib.sha256(text.encode()).hexdigest()[:12]


def upright(image, clockwise):
    """Turn a stored image by the clockwise angle its rotation flag asks for."""
    if clockwise % 90:
        raise ValueError(f"unsupported rotation of {clockwise} degrees")
    return np.ascontiguousarray(np.rot90(image, k=-(clockwise // 90) % 4))


def sample_indices(timestamps_ns, fps):
    """Pick frames so the chosen rate holds in real time, however uneven the video is.

    Without a rate, or if any timestamp is unknown, every frame is kept.
    """
    if fps is None or any(t is None for t in timestamps_ns):
        return list(range(len(timestamps_ns)))
    if fps <= 0:
        raise ValueError("sample_fps must be positive")
    step = NS / fps
    # Timestamps are rounded in the file, so accept a frame slightly before it is due.
    slack = step * 0.05
    chosen, due = [], None
    for i, t in enumerate(timestamps_ns):
        if due is None:
            due = t
        if t >= due - slack:
            chosen.append(i)
            due += step * (int((t + slack - due) // step) + 1)
    return chosen


def _probe(path):
    """Timestamps of all frames, in display order, plus stream facts."""
    try:
        with av.open(str(path)) as box:
            if not box.streams.video:
                raise ValueError(f"{path.name} has no video stream")
            stream = box.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            times, rotation = [], 0
            for i, frame in enumerate(box.decode(stream)):
                if i == 0:
                    rotation = -frame.rotation % 360  # the library reports counterclockwise
                known = frame.pts is not None and frame.time_base is not None
                times.append(round(frame.pts * frame.time_base * NS) if known else None)
            tags = {**box.metadata, **stream.metadata}
            facts = {"codec": stream.codec_context.name, "tags": tags}
    except av.error.FFmpegError as error:
        raise ValueError(f"cannot read {path.name} as video: {error}") from error
    if not times:
        raise ValueError(f"{path.name} contains no decodable frames")
    return times, rotation, facts


def _device(tags):
    parts = [
        tags.get(k) for k in ("com.apple.quicktime.make", "com.apple.quicktime.model",
                              "com.android.manufacturer", "com.android.model")
    ]
    return " ".join(p for p in parts if p) or None


def ingest_video(path, store, work, view, sample_fps):
    """Record a video and write its sampled frames. Returns the recording id."""
    path, work = Path(path), Path(work)
    check_view(view)
    digest = file_sha256(path)
    recording_id = make_recording_id(digest, view, sample_fps)
    if store.rows("recordings", recording_id=recording_id):
        return recording_id

    times, rotation, facts = _probe(path)
    chosen = set(sample_indices(times, sample_fps))
    folder = Path("frames") / recording_id
    (work / folder).mkdir(parents=True, exist_ok=True)

    rows, size = [], None
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i, frame in enumerate(box.decode(stream)):
            image_path = None
            if i in chosen:
                image = upright(frame.to_ndarray(format="bgr24"), rotation)
                size = size or image.shape[1::-1]
                image_path = (folder / f"{i:06d}.jpg").as_posix()
                quality = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                if not cv2.imwrite(str(work / image_path), image, quality):
                    raise OSError(f"could not write frame {i} of {path.name}")
            rows.append({
                "frame_id": f"{recording_id}_{i:06d}", "recording_id": recording_id,
                "frame_index": i, "timestamp_ns": times[i], "sampled": i in chosen,
                "image_path": image_path, "width": size[0], "height": size[1],
            })

    known = [t for t in times if t is not None]
    tags = facts["tags"]
    store.append("frames", rows)
    store.append("recordings", [{
        "recording_id": recording_id, "file_name": path.name, "file_sha256": digest,
        "source": "video", "simulated": False, "view": view,
        "width": size[0], "height": size[1], "rotation_cw": rotation,
        # Time between the first and last frame; the last frame's own length is unknown.
        "duration_s": (max(known) - min(known)) / NS if known else None,
        "frame_count": len(times), "sample_fps": sample_fps, "codec": facts["codec"],
        "device": _device(tags),
        "captured_at": tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time"),
    }])
    return recording_id
