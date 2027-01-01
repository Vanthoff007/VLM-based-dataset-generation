import io
import json
import zipfile

import cv2
import numpy as np
import pytest

from perceptra.benchmark import (
    read_auair,
    read_drashti,
    read_udacity,
    score_arm,
    store_clip,
)


def jpeg(width=64, height=48):
    return cv2.imencode(".jpg", np.full((height, width, 3), 90, np.uint8))[1].tobytes()


def clip(objects, name="a", count=2):
    return {"name": name, "source": "test set", "view": "high-angle", "frames": [
        {"timestamp_ns": i * 10**8, "picture": jpeg, "objects": objects} for i in range(count)]}


def label(frame_id, name, box=(10, 10, 20, 20), track_id=1, score=0.9):
    return {"annotation_id": f"{frame_id}-{track_id}", "frame_id": frame_id, "class_name": name,
            "track_id": track_id, "score": score, "kind": "track",
            **dict(zip(("x1", "y1", "x2", "y2"), box, strict=True))}


def test_a_stored_clip_has_pictures_and_boxes(store, tmp_path):
    recording_id = store_clip(store, tmp_path, clip([{"class_name": "car", "box": (1, 2, 30, 40)}]))
    recording = store.one("recordings", recording_id=recording_id)
    assert (recording["view"], recording["simulated"], recording["width"]) == (
        "high-angle", False, 64)
    frames = store.frames(recording_id, sampled_only=True)
    assert [f["timestamp_ns"] for f in frames] == [0, 10**8]
    assert cv2.imread(str(tmp_path / frames[1]["image_path"])).shape == (48, 64, 3)
    run = store.latest_run("ground_truth", recording_id)
    rows = store.annotations(run["run_id"])
    assert [(r["class_name"], r["x2"], r["kind"]) for r in rows] == [
        ("car", 30.0, "ground_truth")] * 2


def test_storing_a_clip_twice_changes_nothing(store, tmp_path):
    first = store_clip(store, tmp_path, clip([]))
    assert store_clip(store, tmp_path, clip([])) == first
    assert len(store.rows("recordings")) == 1
    assert len(store.rows("frames")) == 2


def test_boxes_are_cut_to_the_picture_and_empty_ones_left_out(store, tmp_path):
    recording_id = store_clip(store, tmp_path, clip([
        {"class_name": "car", "box": (50, 40, 90, 90)},
        {"class_name": "car", "box": (70, 10, 90, 20)}], count=1))
    rows = store.annotations(store.latest_run("ground_truth", recording_id)["run_id"])
    assert [(r["x1"], r["y1"], r["x2"], r["y2"]) for r in rows] == [(50, 40, 64, 48)]


def test_a_picture_that_cannot_be_read_stops_the_import(store, tmp_path):
    broken = clip([])
    broken["frames"][0]["picture"] = lambda: b"not a picture"
    with pytest.raises(ValueError, match="cannot be read"):
        store_clip(store, tmp_path, broken)
    assert store.rows("recordings") == []


def test_what_is_found_on_an_ignored_object_is_neither_right_nor_wrong(store, tmp_path):
    recording_id = store_clip(store, tmp_path, clip([
        {"class_name": None, "box": (10, 10, 20, 20)},
        {"class_name": "car", "box": (30, 30, 40, 40)}], count=1))
    frame = f"{recording_id}_000000"
    labels = {recording_id: [label(frame, "truck"), label(frame, "car", (30, 30, 40, 40), 2)]}
    report = score_arm(store, labels, ("car", "truck"), 0.5)["before"]
    assert (report["truck"]["fp"], report["truck"]["truth"]) == (0, 0)
    assert report["all"] == {"truth": 1, "tp": 1, "fp": 0, "precision": 1.0, "recall": 1.0}


def test_vans_can_be_counted_as_cars(store, tmp_path):
    recording_id = store_clip(store, tmp_path, clip(
        [{"class_name": "van", "box": (10, 10, 20, 20)}], count=1))
    labels = {recording_id: [label(f"{recording_id}_000000", "car")]}
    strict = score_arm(store, labels, ("car", "van"), 0.5)["before"]
    merged = score_arm(store, labels, ("car", "van"), 0.5, same={"van": "car"})["before"]
    assert (strict["car"]["fp"], strict["van"]["fn"]) == (1, 1)
    assert (merged["car"]["tp"], "van" in merged) == (1, False)


def test_classes_without_true_boxes_in_a_set_are_not_scored(store, tmp_path):
    recording_id = store_clip(store, tmp_path, clip([], count=1))
    labels = {recording_id: [label(f"{recording_id}_000000", "person")]}
    report = score_arm(store, labels, ("car",), 0.5)["before"]
    assert "person" not in report and report["all"]["fp"] == 0


def test_the_class_check_is_scored_over_all_clips(store, tmp_path):
    ids = [store_clip(store, tmp_path, clip(
        [{"class_name": "car", "box": (10, 10, 20, 20)}], name, 1)) for name in ("a", "b")]
    labels = {i: [label(f"{i}_000000", "truck")] for i in ids}
    checks = {ids[0]: {"status": {f"{ids[0]}_000000-1": "doubtful"}, "suggested": {1: "car"}},
              ids[1]: {"status": {}, "suggested": {}}}
    report = score_arm(store, labels, ("car", "truck"), 0.5, checks=checks)
    assert [report[k]["all"]["fp"] for k in ("before", "without_doubtful",
                                             "with_suggestions")] == [2, 1, 1]
    assert report["with_suggestions"]["car"]["tp"] == 1


def zipped(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_auair_takes_the_middle_of_each_recording(tmp_path):
    rows = [{"image_name": f"frame_{day}_x_{i:07d}.jpg",
             "time": {"min": 1, "sec": 2, "ms": 200.0 * i},
             "bbox": [{"left": 1, "top": 2, "width": 10, "height": 20, "class": c}]}
            for day, c in (("20190101000000", 0), ("20190102000000", 7)) for i in range(6)]
    marks = zipped(tmp_path / "a.zip", {"annotations.json": json.dumps({
        "categories": ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"],
        "annotations": rows[::-1]})})
    pictures = zipped(tmp_path / "i.zip", {f"images/{r['image_name']}": jpeg() for r in rows})
    first, second = read_auair(marks, pictures, count=2)
    assert first["view"] == "high-angle"
    assert [f["timestamp_ns"] for f in first["frames"]] == [0, 200_000_000]
    assert first["frames"][0]["objects"] == [{"class_name": "person", "box": (1, 2, 11, 22)}]
    assert second["frames"][0]["objects"][0]["class_name"] is None
    assert first["frames"][0]["picture"]() == jpeg()


def test_an_unknown_class_stops_the_import(tmp_path):
    marks = zipped(tmp_path / "a.zip", {"annotations.json": json.dumps({
        "categories": ["Boat"], "annotations": [{
            "image_name": "frame_1_x_0000001.jpg", "time": {"min": 0, "sec": 0, "ms": 0},
            "bbox": [{"left": 1, "top": 2, "width": 10, "height": 20, "class": 0}]}]})})
    pictures = zipped(tmp_path / "i.zip", {})
    with pytest.raises(ValueError, match="Boat"):
        read_auair(marks, pictures, count=1)


def test_drashti_boxes_are_the_upright_boxes_around_the_turned_ones(tmp_path):
    marks = zipped(tmp_path / "l.zip", {"test_original/p.txt":
        "flightHeight:83.21\n10 5 8 20 30 22 32 7 SUV 0 1.0\n1 1 1 5 5 5 5 1 AutoRicksaw 0 2.0\n"})
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "p.jpg").write_bytes(jpeg())
    found = read_drashti(marks, tmp_path / "images")
    assert found["view"] == "top-down"
    assert found["frames"][0]["objects"] == [
        {"class_name": "car", "box": (8, 5, 32, 22)}, {"class_name": None, "box": (1, 1, 5, 5)}]


def test_udacity_takes_evenly_spaced_runs_of_frames(tmp_path):
    import tarfile

    names = [f"{10**9 * i}.jpg" for i in range(1, 9)]
    lines = [f'{n} 1 2 11 22 0 "{c}"' for n in names for c in ("car", "biker")]
    lines += [f'{names[0]} 1 2 3 4 0 "trafficLight" "Red"']
    path = tmp_path / "d.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in {"object-dataset/labels.csv": "\n".join(lines).encode(),
                           **{f"object-dataset/{n}": jpeg() for n in names}}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    first, second = read_udacity(path, clips=2, count=2)
    assert [f["timestamp_ns"] for f in first["frames"]] == [0, 10**9]
    assert first["view"] == "eye-level" and first["name"] != second["name"]
    assert first["frames"][0]["objects"] == [
        {"class_name": "car", "box": (1, 2, 11, 22)}, {"class_name": None, "box": (1, 2, 11, 22)}]
    assert second["frames"][1]["picture"]() == jpeg()
