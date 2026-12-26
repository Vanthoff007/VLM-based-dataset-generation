"""Shared builders. Everything here makes small, real files; nothing needs a GPU or network."""
import json
import os
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from perceptra.store import Store

os.environ["HF_HUB_OFFLINE"] = "1"  # a test that forgets to use a fake fails, and asks no server


def write_video(path, pts_ms, width=64, height=48, painter=None):
    """Write an MP4 whose frames sit at exactly the given millisecond timestamps."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=30)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base = Fraction(1, 1000)
        stream.time_base = Fraction(1, 1000)
        for i, pts in enumerate(pts_ms):
            img = painter(i) if painter else np.full((height, width, 3), 40 + i, np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


def set_mp4_rotation(path, clockwise):
    """Patch the display matrix in the track header, the way phones record rotation."""
    fixed = {90: (0, 1, -1, 0), 180: (-1, 0, 0, -1), 270: (0, -1, 1, 0)}[clockwise]
    data = bytearray(path.read_bytes())
    at = data.index(b"tkhd") + 4
    assert data[at] == 0, "expected a version 0 track header"
    matrix = at + 40
    a, b, c, d = (v * 0x10000 for v in fixed)
    for k, v in enumerate((a, b, 0, c, d, 0, 0, 0, 0x40000000)):
        data[matrix + 4 * k : matrix + 4 * k + 4] = int(v).to_bytes(4, "big", signed=True)
    path.write_bytes(bytes(data))


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "store")


BACKGROUND = (0, 0, 0)
RED, GREEN, STRAY = (200, 10, 10), (10, 200, 10), (9, 9, 99)


def write_airsim(folder, shot="drone_top", stray=False):
    """Three frames at uneven times: a car moving right and a person who disappears."""
    images = folder / "images"
    images.mkdir(parents=True)
    rows = ["VehicleName\tTimeStamp\tPOS_X\tPOS_Y\tPOS_Z\tQ_W\tQ_X\tQ_Y\tQ_Z\tImageFile"]
    for i, ms in enumerate((1_700_000_000_000, 1_700_000_000_130, 1_700_000_000_410)):
        scene = np.full((60, 80, 3), 90, np.uint8)
        seg = np.zeros((60, 80, 3), np.uint8)
        seg[10:30, 5 + 10 * i : 25 + 10 * i] = RED
        if i < 2:
            seg[40:50, 60:66] = GREEN
        if stray:
            seg[55:58, 0:3] = STRAY
        names = [f"img_Drone1_0_{t}_{ms * 1_000_000 + t}.png" for t in (0, 5)]
        cv2.imwrite(str(images / names[0]), scene)
        cv2.imwrite(str(images / names[1]), cv2.cvtColor(seg, cv2.COLOR_RGB2BGR))
        rows.append(f"Drone1\t{ms}\t{i}\t0\t-20\t1\t0\t0\t0\t{';'.join(names)}")
    (folder / "airsim_rec.txt").write_text("\n".join(rows) + "\n")
    (folder / "labels.json").write_text(json.dumps({
        "background_rgb": list(BACKGROUND),
        "objects": [
            {"id": 1, "rgb": list(RED), "name": "Car_1", "class": "vehicle"},
            {"id": 2, "rgb": list(GREEN), "name": "Ped_1", "class": "pedestrian"},
        ]}))
    (folder / "clip.json").write_text(
        json.dumps({"shot": shot, "source": "AirSim", "simulated": True}))
    return folder


def write_airsim_frames(folder, pitch=-90.0, frames=3):
    """The other layout: numbered frames in rgb/ and seg/, with tables beside them."""
    for name in ("rgb", "seg"):
        (folder / name).mkdir(parents=True)
    rows = ["frame,scenario_time_s,sim_time_ns,x,y,z,yaw_deg,pitch_deg,roll_deg"]
    for i in range(frames):
        seg = np.zeros((60, 80, 3), np.uint8)
        seg[10:30, 5 + 10 * i : 25 + 10 * i] = RED
        seg[40:44, 60:64] = GREEN
        cv2.imwrite(str(folder / "rgb" / f"{i:06d}.png"), np.full((60, 80, 3), 90, np.uint8))
        cv2.imwrite(str(folder / "seg" / f"{i:06d}.png"), cv2.cvtColor(seg, cv2.COLOR_RGB2BGR))
        rows.append(f"{i},{i / 10},{310000000 + i},1.0,2.0,-45.0,270.0,{pitch},0.0")
    (folder / "camera.csv").write_text("\n".join(rows) + "\n")
    (folder / "objects.json").write_text(json.dumps({
        "background": {"id": 0, "colour_rgb": list(BACKGROUND)},
        "objects": [
            {"id": 1, "label": "car_1", "class": "car", "colour_rgb": list(RED), "moving": True},
            {"id": 2, "label": "ped_1", "class": "person", "colour_rgb": list(GREEN)},
        ]}))
    return folder


@pytest.fixture
def airsim_dir(tmp_path):
    return write_airsim(tmp_path / "sim_clip")
