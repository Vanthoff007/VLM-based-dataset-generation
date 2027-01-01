import json

import pytest
from conftest import write_video

from perceptra.export import export_dataset, trace, validate_dataset
from perceptra.ingest import ingest_video


@pytest.fixture
def tracked(tmp_path, store):
    """A ten-frame recording with one tracked car per frame, one box hanging over the edge."""
    clip = write_video(tmp_path / "a.mp4", [i * 100 for i in range(10)])
    work = tmp_path / "work"
    rec = ingest_video(clip, store, work, view="top-down", sample_fps=None)
    store.append("class_versions", [{
        "class_version_id": "cv", "recording_id": rec, "origin": "vlm", "approved": False,
        "classes": [{"name": "bus", "definition": ""}, {"name": "car", "definition": ""}]}])
    det, trk = [], []
    for i, f in enumerate(store.frames(rec)):
        base = {"frame_id": f["frame_id"], "recording_id": rec, "class_name": "car", "score": 0.8,
                "x1": -3.0 if i == 0 else 10.0, "y1": 5.0, "x2": 30.0, "y2": 25.0}
        det.append({**base, "annotation_id": f"d{i}", "run_id": "rd", "kind": "detection"})
        trk.append({**base, "annotation_id": f"t{i}", "run_id": "rt", "kind": "track",
                    "parent_id": f"d{i}", "track_id": 4})
    store.append("annotations", det + trk)
    store.append("runs", [
        {"run_id": "rd", "stage": "detect", "recording_id": rec, "model": "llmdet",
         "revision": "r", "prompts": ["bus", "car"], "settings": {"class_version_id": "cv"}},
        {"run_id": "rt", "stage": "track", "recording_id": rec, "model": "botsort",
         "input_runs": ["rd"]}])
    return rec, work


def make(tracked, store, tmp_path):
    rec, work = tracked
    version = export_dataset(rec, store, work, tmp_path / "out", val_fraction=0.2, min_side=1,
                             track_run_id="rt")
    return version, tmp_path / "out" / version


def test_export_is_valid_and_fully_traceable(tracked, store, tmp_path):
    version, folder = make(tracked, store, tmp_path)
    assert validate_dataset(folder, store) == []
    info = trace(store, version, 1)
    assert info["frame"]["timestamp_ns"] == 0
    assert [r["stage"] for r in info["runs"]] == ["track", "detect"]
    assert info["class_version"]["class_version_id"] == "cv"


def test_boxes_are_clipped_and_yolo_matches_coco(tracked, store, tmp_path):
    _, folder = make(tracked, store, tmp_path)
    coco = json.loads((folder / "annotations" / "instances_train.json").read_text())
    assert coco["annotations"][0]["bbox"] == [0.0, 5.0, 30.0, 20.0]
    label = folder / "labels" / "train" / (coco["images"][0]["file_name"].split("/")[-1][:-4] + ".txt")
    cls, cx, cy, w, h = map(float, label.read_text().split())
    assert (cls, cx * 64, cy * 48, w * 64, h * 48) == pytest.approx((1, 15, 15, 30, 20), abs=1e-3)


def test_validation_split_is_the_last_part_of_the_clip(tracked, store, tmp_path):
    _, folder = make(tracked, store, tmp_path)
    times = {}
    for split in ("train", "val"):
        coco = json.loads((folder / "annotations" / f"instances_{split}.json").read_text())
        times[split] = [i["timestamp_ns"] for i in coco["images"]]
    assert len(times["train"]) == 8 and len(times["val"]) == 2
    assert max(times["train"]) < min(times["val"])


def test_same_input_gives_the_same_version(tracked, store, tmp_path):
    first, _ = make(tracked, store, tmp_path)
    assert make(tracked, store, tmp_path)[0] == first
    assert len(store.rows("dataset_versions")) == 1


def test_validation_notices_damage(tracked, store, tmp_path):
    _, folder = make(tracked, store, tmp_path)
    path = folder / "annotations" / "instances_train.json"
    coco = json.loads(path.read_text())
    coco["annotations"][0]["bbox"][2] = 500
    coco["annotations"][1]["category_id"] = 99
    coco["annotations"][2]["annotation_id"] = "made-up"
    path.write_text(json.dumps(coco))
    next((folder / "labels" / "val").glob("*.txt")).write_text("1 0.5 0.5 3.0 0.1\n")
    problems = " | ".join(validate_dataset(folder, store))
    for word in ("outside", "category", "made-up", "YOLO"):
        assert word in problems


def add_check(store, rec, doubtful):
    store.append("quality_checks", [
        {"check_id": f"c{i}", "annotation_id": f"t{i}", "recording_id": rec, "run_id": "rc",
         "status": "doubtful" if i in doubtful else "passed",
         "reasons": [{"check": "short", "detail": "x"}] if i in doubtful else []}
        for i in range(10)])
    store.append("runs", [{"run_id": "rc", "stage": "check", "recording_id": rec,
                           "model": "rules", "input_runs": ["rt", "rd"]}])


def export(tracked, store, tmp_path, **more):
    rec, work = tracked
    version = export_dataset(rec, store, work, tmp_path / "out", val_fraction=0.2, min_side=1,
                             track_run_id="rt", **more)
    return version, tmp_path / "out" / version


def test_all_labels_keep_the_version_id_they_always_had(tracked, store, tmp_path):
    from perceptra.runs import key_of
    old = "ds_" + key_of(track_run="rt", settings={"val_fraction": 0.2, "min_side": 1})[:12]
    assert export(tracked, store, tmp_path)[0] == old
    assert export(tracked, store, tmp_path, labels="all")[0] == old


def test_passed_labels_only_and_the_choice_is_recorded(tracked, store, tmp_path):
    add_check(store, tracked[0], doubtful={1, 2, 9})
    every, _ = export(tracked, store, tmp_path)
    version, folder = export(tracked, store, tmp_path, labels="passed", check_run_id="rc")
    assert version != every and validate_dataset(folder, store) == []
    kept = {r["annotation_id"] for r in store.rows("dataset_labels", dataset_version_id=version)}
    assert kept == {f"t{i}" for i in (0, 3, 4, 5, 6, 7, 8)}
    stats = store.one("dataset_versions", dataset_version_id=version)["stats"]
    assert (stats["selection"], stats["labels"], stats["left_out"]) == ("passed", 7, 3)
    assert store.one("dataset_versions", dataset_version_id=every)["stats"]["selection"] == "all"
    provenance = json.loads((folder / "provenance.json").read_text())
    assert provenance["dataset"]["settings"]["labels"] == "passed"
    assert "rc" in [r["run_id"] for r in provenance["runs"]]


def test_passed_only_needs_a_check_of_the_same_tracks(tracked, store, tmp_path):
    with pytest.raises(ValueError, match="check"):
        export(tracked, store, tmp_path, labels="passed")
    store.append("runs", [{"run_id": "other", "stage": "check", "recording_id": tracked[0],
                           "model": "rules", "input_runs": ["rx", "rd"]}])
    with pytest.raises(ValueError, match="other tracks"):
        export(tracked, store, tmp_path, labels="passed", check_run_id="other")
    with pytest.raises(ValueError, match="all or passed"):
        export(tracked, store, tmp_path, labels="good")


def test_trace_shows_why_a_label_was_doubted(tracked, store, tmp_path):
    add_check(store, tracked[0], doubtful={1})
    version, _ = export(tracked, store, tmp_path)
    assert trace(store, version, 1, "rc")["quality"]["status"] == "passed"
    assert trace(store, version, 2, "rc")["quality"]["reasons"][0]["check"] == "short"
