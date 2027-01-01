import pytest

from perceptra.store import SCHEMAS, Store


def run_row(**over):
    return {"run_id": "r1", "stage": "detect", "recording_id": "rec", "model": "m",
            "revision": "abc", "cache_key": "k1", "settings": {"t": 0.3}, "prompts": ["car"], **over}


def test_rows_survive_reopening(tmp_path):
    Store(tmp_path).append("runs", [run_row()])
    rows = Store(tmp_path).rows("runs")
    assert rows[0]["run_id"] == "r1"
    assert rows[0]["settings"] == {"t": 0.3}


def test_append_never_rewrites_existing_files(store):
    store.append("runs", [run_row()])
    before = {p: p.read_bytes() for p in store.root.rglob("*.parquet")}
    store.append("runs", [run_row(run_id="r2")])
    assert all(p.read_bytes() == data for p, data in before.items())
    assert {r["run_id"] for r in store.rows("runs")} == {"r1", "r2"}


def test_unknown_columns_are_rejected(store):
    with pytest.raises(ValueError, match="nonsense"):
        store.append("runs", [run_row(nonsense=1)])


def test_missing_values_stay_unknown(store):
    store.append("runs", [run_row()])
    assert store.rows("runs")[0]["peak_vram_mb"] is None


def test_rows_filters_on_equality(store):
    store.append("runs", [run_row(), run_row(run_id="r2", stage="track")])
    assert [r["run_id"] for r in store.rows("runs", stage="track")] == ["r2"]


def test_annotations_of_an_unfinished_run_are_invisible(store):
    ann = {"annotation_id": "a1", "frame_id": "f", "recording_id": "rec", "run_id": "r1",
           "kind": "detection", "class_name": "car", "x1": 0.0, "y1": 0.0, "x2": 5.0, "y2": 5.0}
    store.append("annotations", [ann])
    assert store.annotations("r1") == []
    store.append("runs", [run_row()])
    assert [a["annotation_id"] for a in store.annotations("r1")] == ["a1"]


def test_cached_run_found_by_key_only(store):
    store.append("runs", [run_row()])
    assert store.cached_run("k1")["run_id"] == "r1"
    assert store.cached_run("other") is None


def test_quality_checks_of_an_unfinished_run_are_invisible(store):
    store.append("quality_checks", [{
        "check_id": "c1", "annotation_id": "a1", "recording_id": "rec", "run_id": "r1",
        "status": "doubtful", "reasons": [{"check": "short", "detail": "2 labels"}]}])
    assert store.checks("r1") == {}
    store.append("runs", [run_row()])
    assert store.checks("r1")["a1"]["reasons"] == [{"check": "short", "detail": "2 labels"}]


def test_records_written_before_a_column_existed_stay_readable(store, monkeypatch):
    label = {"annotation_id": "a1", "frame_id": "f", "recording_id": "rec", "run_id": "r1"}
    now = dict(SCHEMAS["annotations"])
    monkeypatch.setitem(SCHEMAS, "annotations", {k: v for k, v in now.items() if k != "model"})
    store.append("annotations", [label])
    monkeypatch.setitem(SCHEMAS, "annotations", now)
    assert store.rows("annotations")[0]["model"] is None
    store.append("annotations", [{**label, "annotation_id": "a2", "model": "m"}])
    assert [a["model"] for a in store.rows("annotations")] == [None, "m"]
