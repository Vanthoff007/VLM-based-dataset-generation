import json

import cv2
import numpy as np
import pytest
from conftest import BACKGROUND, GREEN, RED, STRAY, write_airsim, write_airsim_frames

from perceptra.airsim import (
    import_airsim,
    is_airsim_folder,
    objects_in_segmentation,
    rle_decode,
    rle_encode,
)


def test_recorded_timestamps_are_used_unchanged(airsim_dir, store, tmp_path):
    rec = import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    assert [f["timestamp_ns"] for f in store.frames(rec)] == [
        1_700_000_000_000_000_000, 1_700_000_000_130_000_000, 1_700_000_000_410_000_000]


@pytest.mark.parametrize("shot,view", [
    ("phone", "eye-level"), ("drone_high", "high-angle"), ("drone_top", "top-down")])
def test_shot_becomes_view_and_recording_is_marked_simulated(tmp_path, store, shot, view):
    folder = write_airsim(tmp_path / shot, shot=shot)
    rec = import_airsim(folder, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    row = store.one("recordings", recording_id=rec)
    assert (row["view"], row["simulated"], row["source"]) == (view, True, "AirSim")


def test_models_only_ever_see_scene_images(airsim_dir, store, tmp_path):
    rec = import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    for frame in store.frames(rec):
        img = cv2.imread(str(tmp_path / "work" / frame["image_path"]))
        assert (img == 90).all()
    copied = list((tmp_path / "work").rglob("*.*g"))
    assert len(copied) == 3


def test_boxes_masks_and_identities_come_from_colours(airsim_dir, store, tmp_path):
    rec = import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    truth = store.annotations(store.latest_run("ground_truth", rec)["run_id"])
    cars = [a for a in truth if a["class_name"] == "vehicle"]
    assert [(a["x1"], a["y1"], a["x2"], a["y2"]) for a in cars] == [
        (5, 10, 25, 30), (15, 10, 35, 30), (25, 10, 45, 30)]
    assert {a["track_id"] for a in cars} == {1}
    assert len([a for a in truth if a["class_name"] == "pedestrian"]) == 2
    assert rle_decode(cars[0]["mask"]).sum() == 400


def test_occluded_object_gets_the_box_of_its_visible_pixels():
    seg = np.zeros((20, 20, 3), np.uint8)
    seg[5:15, 0:20] = RED
    seg[5:15, 10:20] = GREEN  # the green object stands in front
    labels = {RED: {"id": 1}, GREEN: {"id": 2}}
    found, _ = objects_in_segmentation(seg, labels, BACKGROUND)
    assert found[1][0] == (0, 5, 10, 15)


def test_unknown_colours_are_reported_with_their_size(tmp_path, store):
    folder = write_airsim(tmp_path / "c", stray=True)
    rec = import_airsim(folder, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    stats = store.latest_run("ground_truth", rec)["stats"]
    assert stats["unmatched_colours"] == [{"rgb": list(STRAY), "pixels": 27, "frames": 3}]


def test_small_objects_are_kept_apart_and_counted(airsim_dir, store, tmp_path):
    rec = import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=100)
    run = store.latest_run("ground_truth", rec)
    kinds = {(a["class_name"], a["kind"]) for a in store.annotations(run["run_id"])}
    assert kinds == {("vehicle", "ground_truth"), ("pedestrian", "ground_truth_small")}
    assert run["stats"]["too_small"] == 2 and run["stats"]["objects"] == 3


def test_rle_round_trip():
    mask = np.random.default_rng(0).random((13, 7)) > 0.5
    assert (rle_decode(rle_encode(mask)) == mask).all()
    first_pixel_set = np.ones((2, 2), bool)
    assert rle_encode(first_pixel_set)["counts"] == [0, 4]


def test_image_names_cannot_escape_the_recording(airsim_dir, store, tmp_path):
    rec = airsim_dir / "airsim_rec.txt"
    rec.write_text(rec.read_text().replace("img_Drone1_0_0", "../img_Drone1_0_0", 1))
    with pytest.raises(ValueError, match="image name"):
        import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)


def test_two_objects_with_one_colour_are_an_error(airsim_dir, store, tmp_path):
    path = airsim_dir / "labels.json"
    labels = json.loads(path.read_text())
    labels["objects"][1]["rgb"] = labels["objects"][0]["rgb"]
    path.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="same colour"):
        import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)


def test_missing_file_is_named(airsim_dir, store, tmp_path):
    (airsim_dir / "clip.json").unlink()
    with pytest.raises(ValueError, match="clip.json"):
        import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)


def test_a_folder_of_numbered_frames_is_imported(tmp_path, store):
    folder = write_airsim_frames(tmp_path / "clip")
    assert is_airsim_folder(folder)
    rec = import_airsim(folder, store, tmp_path / "work", sample_fps=10, min_pixels=20)
    recording = store.one("recordings", recording_id=rec)
    assert (recording["view"], recording["simulated"], recording["frame_count"]) == (
        "top-down", True, 3)
    frames = store.frames(rec, sampled_only=True)
    assert [f["timestamp_ns"] for f in frames] == [0, 100_000_000, 200_000_000]
    assert frames[0]["metadata"]["pitch_deg"] == -90.0
    truth = store.annotations(store.latest_run("ground_truth", rec)["run_id"])
    assert [(a["x1"], a["x2"], a["track_id"]) for a in truth if a["class_name"] == "car"] == [
        (5, 25, 1), (15, 35, 1), (25, 45, 1)]
    assert {a["kind"] for a in truth if a["class_name"] == "person"} == {"ground_truth_small"}
    assert len(list((tmp_path / "work").rglob("*.png"))) == 3  # colour frames only


@pytest.mark.parametrize(("pitch", "view"), [
    (-2.5, "eye-level"), (-40.0, "high-angle"), (-89.9, "top-down")])
def test_the_camera_pitch_gives_the_view(tmp_path, store, pitch, view):
    folder = write_airsim_frames(tmp_path / "clip", pitch)
    rec = import_airsim(folder, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    assert store.one("recordings", recording_id=rec)["view"] == view


def test_a_missing_segmentation_frame_is_an_error(tmp_path, store):
    folder = write_airsim_frames(tmp_path / "clip")
    (folder / "seg" / "000001.png").unlink()
    with pytest.raises(ValueError, match="seg/000001.png"):
        import_airsim(folder, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    assert store.rows("recordings") == []
