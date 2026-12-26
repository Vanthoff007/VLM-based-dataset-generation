import cv2
import numpy as np
import pytest
from conftest import set_mp4_rotation, write_video

from perceptra.ingest import ingest_video, sample_indices, upright

VFR = [0, 33, 100, 140, 400, 433, 900]


def test_variable_frame_rate_timestamps_are_kept(tmp_path, store):
    clip = write_video(tmp_path / "vfr.mp4", VFR)
    rec = ingest_video(clip, store, tmp_path / "work", view="eye-level", sample_fps=None)
    times = [f["timestamp_ns"] for f in store.frames(rec)]
    assert times == [ms * 1_000_000 for ms in VFR]


def test_sampling_follows_time_not_frame_count():
    ns = [ms * 1_000_000 for ms in VFR]
    assert sample_indices(ns, fps=10) == [0, 2, 4, 6]


def test_sampling_keeps_everything_when_timestamps_are_unknown():
    assert sample_indices([None, None, None], fps=1) == [0, 1, 2]


def test_regular_video_sampled_at_a_third_of_its_rate():
    ns = [round(i * 1e9 / 30) for i in range(30)]
    assert sample_indices(ns, fps=10) == list(range(0, 30, 3))


@pytest.mark.parametrize("clockwise", [90, 180, 270])
def test_rotation_flag_is_applied(tmp_path, store, clockwise):
    def corner(_):
        img = np.zeros((48, 64, 3), np.uint8)
        img[:16, :16] = 255  # top-left as stored
        return img

    clip = write_video(tmp_path / "rot.mp4", [0, 33], painter=corner)
    set_mp4_rotation(clip, clockwise)
    rec = ingest_video(clip, store, tmp_path / "work", view=None, sample_fps=None)
    row = store.rows("recordings", recording_id=rec)[0]
    frame = store.frames(rec)[0]
    img = cv2.imread(str(tmp_path / "work" / frame["image_path"]))
    h, w = img.shape[:2]
    assert (w, h) == ((48, 64) if clockwise in (90, 270) else (64, 48)) == (row["width"], row["height"])
    assert row["rotation_cw"] == clockwise
    expected = {90: (4, w - 5), 180: (h - 5, w - 5), 270: (h - 5, 4)}[clockwise]
    assert img[expected].mean() > 200
    assert img[h // 2, w // 2].mean() < 60


def test_upright_rejects_odd_angles():
    with pytest.raises(ValueError, match="45"):
        upright(np.zeros((2, 2, 3), np.uint8), 45)


def test_unknown_metadata_stays_unknown(tmp_path, store):
    clip = write_video(tmp_path / "a.mp4", [0, 33])
    rec = ingest_video(clip, store, tmp_path / "work", view=None, sample_fps=None)
    row = store.rows("recordings", recording_id=rec)[0]
    assert row["view"] is None and row["device"] is None and row["captured_at"] is None


def test_same_file_is_not_ingested_twice(tmp_path, store):
    clip = write_video(tmp_path / "a.mp4", [0, 33])
    args = (store, tmp_path / "work")
    first = ingest_video(clip, *args, view="eye-level", sample_fps=10)
    assert ingest_video(clip, *args, view="eye-level", sample_fps=10) == first
    assert len(store.rows("recordings")) == 1


def test_stored_path_does_not_leak_the_home_folder(tmp_path, store):
    clip = write_video(tmp_path / "a.mp4", [0, 33])
    rec = ingest_video(clip, store, tmp_path / "work", view=None, sample_fps=None)
    assert store.rows("recordings", recording_id=rec)[0]["file_name"] == "a.mp4"


def test_file_without_video_is_an_error(tmp_path, store):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="x.mp4"):
        ingest_video(bad, store, tmp_path / "work", view=None, sample_fps=None)


def test_unknown_view_name_is_rejected(tmp_path, store):
    clip = write_video(tmp_path / "a.mp4", [0, 33])
    with pytest.raises(ValueError, match="sideways"):
        ingest_video(clip, store, tmp_path / "work", view="sideways", sample_fps=None)
