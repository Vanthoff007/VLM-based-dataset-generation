import json

import pytest
from conftest import write_video

from perceptra.airsim import import_airsim
from perceptra.evaluate import evaluate_recordings, load_mapping, pick_frames, score
from perceptra.ingest import ingest_video


def obj(cls, x, track=None, score_=0.9):
    return {"class_name": cls, "box": (x, 0, x + 10, 10), "track_id": track, "score": score_}


def test_perfect_result():
    frames = [([obj("car", 0, 1)], [obj("car", 0, 7)])] * 3
    car = score(frames)["car"]
    assert (car["precision"], car["recall"], car["ap50"], car["id_switches"]) == (1, 1, 1, 0)


def test_misses_and_false_alarms():
    frames = [([obj("car", 0), obj("car", 50)], [obj("car", 0), obj("car", 200, score_=0.5)])]
    car = score(frames)["car"]
    assert (car["tp"], car["fp"], car["fn"]) == (1, 1, 1)
    assert car["precision"] == car["recall"] == car["ap50"] == 0.5


def test_a_second_box_on_one_object_is_a_false_alarm():
    car = score([([obj("car", 0)], [obj("car", 0), obj("car", 1, score_=0.8)])])["car"]
    assert (car["tp"], car["fp"]) == (1, 1)


def test_false_alarm_ranked_first_lowers_ap():
    frames = [([obj("car", 0)], [obj("car", 100, score_=0.95), obj("car", 0, score_=0.6)])]
    assert score(frames)["car"]["ap50"] == 0.5


def test_identity_switch_is_counted_across_a_gap():
    frames = [([obj("car", 0, 1)], [obj("car", 0, 7)]),
              ([obj("car", 0, 1)], []),
              ([obj("car", 0, 1)], [obj("car", 0, 8)]),
              ([obj("car", 0, 1)], [obj("car", 0, 8)])]
    assert score(frames)["car"]["id_switches"] == 1


def test_class_without_ground_truth_has_no_recall():
    car = score([([], [obj("car", 0)])])["car"]
    assert car["recall"] is None and car["ap50"] is None and car["precision"] == 0


def test_finding_an_object_too_small_to_count_is_neither_right_nor_wrong():
    small = {**obj("car", 50, 2), "small": True}
    car = score([([obj("car", 0, 1), small], [obj("car", 0, 7), obj("car", 50, 8)])])["car"]
    assert (car["truth"], car["tp"], car["fp"], car["fn"]) == (1, 1, 0, 0)
    assert car["small"] == 1


def test_a_small_object_does_not_take_a_box_from_a_counted_one():
    small = {**obj("car", 1, 2), "small": True}
    car = score([([small, obj("car", 3, 1)], [obj("car", 1, 7)])])["car"]
    assert (car["tp"], car["fp"], car["id_switches"]) == (1, 0, 0)


def test_mapping_file_is_created_and_lists_what_is_unmapped(tmp_path):
    path = tmp_path / "map.yaml"
    mapping, unmapped = load_mapping(path, proposed=["car", "bus"], truth=["vehicle", "bus"])
    assert mapping == {"bus": "bus"} and unmapped == ["car"]
    path.write_text(path.read_text().replace("car: null", "car: vehicle"))
    assert load_mapping(path, ["car", "bus"], ["vehicle", "bus"]) == (
        {"bus": "bus", "car": "vehicle"}, [])


def test_mapping_to_a_class_that_does_not_exist_is_an_error(tmp_path):
    path = tmp_path / "map.yaml"
    path.write_text("mapping: {car: lorry}\n")
    with pytest.raises(ValueError, match="lorry"):
        load_mapping(path, ["car"], ["vehicle"])


def add_tracks(store, rec, boxes, cls="car"):
    rows = [{"annotation_id": f"{rec}_{i}", "frame_id": f["frame_id"], "recording_id": rec,
             "run_id": f"run_{rec}", "kind": "track", "class_name": cls, "score": 0.9,
             "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "track_id": 1}
            for i, (f, b) in enumerate(zip(store.frames(rec), boxes, strict=True))]
    store.append("annotations", rows)
    store.append("runs", [{"run_id": f"run_{rec}", "stage": "track", "recording_id": rec}])


def tracks_of(store, rec):
    return [store.one("runs", run_id=f"run_{rec}")]


def test_simulated_recording_is_scored_and_labelled_simulated(airsim_dir, store, tmp_path):
    rec = import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=1)
    add_tracks(store, rec, [(5, 10, 25, 30), (15, 10, 35, 30), (25, 10, 45, 30)])
    (tmp_path / "map.yaml").write_text("mapping: {car: vehicle}\n")
    report = evaluate_recordings(store, tracks_of(store, rec), tmp_path / "map.yaml")
    group = report["groups"][0]
    assert (group["view"], group["simulated"]) == ("top-down", True)
    assert "SIMULATED" in group["label"] and "not real-world" in group["label"]
    assert group["classes"]["vehicle"]["ap50"] == 1
    assert group["classes"]["pedestrian"]["recall"] == 0
    assert report["unmapped_truth"] == ["pedestrian"]


def test_small_simulated_objects_reach_the_score_as_small(airsim_dir, store, tmp_path):
    rec = import_airsim(airsim_dir, store, tmp_path / "work", sample_fps=None, min_pixels=100)
    add_tracks(store, rec, [(60, 40, 66, 50)] * 3, cls="pedestrian")
    person = evaluate_recordings(store, tracks_of(store, rec), tmp_path / "m.yaml")["groups"][0]["classes"][
        "pedestrian"]
    assert (person["truth"], person["small"], person["fp"]) == (0, 2, 1)


def hand_labelled(tmp_path, store):
    clip = write_video(tmp_path / "a.mp4", [i * 100 for i in range(10)])
    rec = ingest_video(clip, store, tmp_path / "work", view="eye-level", sample_fps=None)
    add_tracks(store, rec, [(5, 5, 25, 25)] * 10)
    folder = pick_frames(store, rec, tmp_path / "work", tmp_path / "hand", 4, ["car"])
    return rec, folder / "labels.json"


def test_picked_frames_spread_over_the_clip_without_any_labels(tmp_path, store):
    _, path = hand_labelled(tmp_path, store)
    coco = json.loads(path.read_text())
    assert [i["timestamp_ns"] // 100_000_000 for i in coco["images"]] == [1, 3, 6, 8]
    assert coco["annotations"] == []
    assert not any(i["reviewed"] for i in coco["images"])


def test_unreviewed_hand_labels_are_refused(tmp_path, store):
    rec, path = hand_labelled(tmp_path, store)
    with pytest.raises(ValueError, match="reviewed"):
        evaluate_recordings(store, tracks_of(store, rec), tmp_path / "m.yaml", hand_labels=[path])


def test_only_reviewed_frames_are_scored(tmp_path, store):
    rec, path = hand_labelled(tmp_path, store)
    coco = json.loads(path.read_text())
    coco["images"][0]["reviewed"] = True
    coco["annotations"] = [{"id": 1, "image_id": coco["images"][0]["id"], "category_id": 1,
                            "bbox": [5, 5, 20, 20]}]
    path.write_text(json.dumps(coco))
    group = evaluate_recordings(store, tracks_of(store, rec), tmp_path / "m.yaml", hand_labels=[path])["groups"][0]
    assert group["simulated"] is False and group["frames"] == 1
    assert group["classes"]["car"]["tp"] == 1 and group["classes"]["car"]["fp"] == 0
    assert group["classes"]["car"]["id_switches"] is None  # hand labels carry no identities


def test_hand_labels_are_not_replaced_by_picking_again(tmp_path, store):
    rec, path = hand_labelled(tmp_path, store)
    path.write_text("my work")
    with pytest.raises(FileExistsError):
        pick_frames(store, rec, tmp_path / "work", tmp_path / "hand", 4, ["car"])
    assert path.read_text() == "my work"
