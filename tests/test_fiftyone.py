import json
import sys
from types import SimpleNamespace

import pytest

from perceptra.fiftyone_export import check_records, open_in_fiftyone, samples

CHECKS = {"a1": {"status": "doubtful", "reasons": [{"check": "size", "detail": "too long"}]}}


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / "ds_abc"
    (folder / "annotations").mkdir(parents=True)
    for split in ("train", "val"):
        image = {"id": 1, "file_name": f"images/{split}/f.jpg", "width": 200, "height": 100,
                 "frame_id": f"f_{split}", "frame_index": 7, "timestamp_ns": 5_000, "metadata": {}}
        boxes = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 10, 40, 50],
                  "score": 0.5, "track_id": 3, "annotation_id": "a1", "run_id": "r",
                  "model": "llmdet"}] if split == "train" else []
        (folder / "annotations" / f"instances_{split}.json").write_text(json.dumps(
            {"images": [image], "annotations": boxes, "categories": [{"id": 1, "name": "car"}]}))
    return folder


def test_samples_keep_time_track_model_and_check(dataset):
    train, val = samples(dataset, CHECKS)
    assert train["filepath"] == str(dataset.resolve() / "images/train/f.jpg")
    assert (train["tags"], train["timestamp_ns"], train["frame_index"]) == (["train"], 5_000, 7)
    assert train["labels"] == [{
        "label": "car", "bounding_box": [0.1, 0.1, 0.2, 0.5], "confidence": 0.5, "index": 3,
        "annotation_id": "a1", "run_id": "r", "model": "llmdet", "check": "doubtful",
        "reasons": ["size: too long"]}]
    assert val["labels"] == []


def test_a_label_without_a_check_says_so(dataset):
    train, _ = samples(dataset, {})
    assert (train["labels"][0]["check"], train["labels"][0]["reasons"]) == ("unchecked", [])


def test_a_missing_dataset_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="is no dataset in"):
        samples(tmp_path / "none", {})


def test_without_fiftyone_the_message_says_how_to_install_it(dataset, monkeypatch):
    monkeypatch.setitem(sys.modules, "fiftyone", None)
    with pytest.raises(ValueError, match="uv run --extra fiftyone"):
        open_in_fiftyone(dataset, {}, "name")


class FakeDataset:
    def __init__(self, name, persistent):
        self.name, self.persistent, self.samples = name, persistent, []

    def add_samples(self, found):
        self.samples += found


def test_an_existing_fiftyone_dataset_is_never_replaced(dataset, monkeypatch):
    made = {}

    def new(name, persistent):
        made[name] = FakeDataset(name, persistent)
        return made[name]

    fake = SimpleNamespace(
        dataset_exists=made.__contains__, Dataset=new, Sample=lambda **k: k,
        Detections=lambda detections: detections, Detection=lambda **k: k)
    monkeypatch.setitem(sys.modules, "fiftyone", fake)
    found = open_in_fiftyone(dataset, CHECKS, "name")
    assert len(found.samples) == 2 and found.persistent
    assert found.samples[0]["perceptra"][0]["label"] == "car"
    with pytest.raises(ValueError, match="already has a dataset called name"):
        open_in_fiftyone(dataset, CHECKS, "name")


def test_check_records_come_from_the_newest_check_of_these_tracks(store):
    store.append("dataset_versions", [{"dataset_version_id": "ds", "recording_id": "rec",
                                       "track_run_id": "t"}])
    assert check_records(store, "ds") == {}
    store.append("runs", [
        {"run_id": run, "stage": "check", "recording_id": "rec", "input_runs": [tracks]}
        for run, tracks in (("old", "t"), ("new", "t"), ("other", "t2"))])
    store.append("quality_checks", [
        {"check_id": run, "annotation_id": "a", "run_id": run, "status": status, "reasons": []}
        for run, status in (("old", "passed"), ("new", "doubtful"), ("other", "passed"))])
    assert check_records(store, "ds")["a"]["status"] == "doubtful"
