import pytest

from perceptra.classes import (
    made_by_person,
    parse_proposal,
    read_class_file,
    register_classes,
    write_class_file,
)

REPLY = """Here you go:
```json
[{"name": "Car", "definition": "A passenger vehicle."},
 {"name": "car", "definition": "duplicate"},
 {"name": "traffic light", "definition": "A signal, for drivers."}]
```"""


def test_reply_is_reduced_to_clean_unique_classes():
    assert parse_proposal(REPLY, 10) == [
        {"name": "car", "definition": "A passenger vehicle."},
        {"name": "traffic light", "definition": "A signal, for drivers."}]


def test_class_limit_is_respected():
    assert len(parse_proposal(REPLY, 1)) == 1


def test_reply_cut_off_mid_list_keeps_the_complete_entries():
    cut = '[{"name": "car", "definition": "A car."}, {"name": "bus", "defin'
    assert [c["name"] for c in parse_proposal(cut, 10)] == ["car"]


def test_reply_without_classes_is_an_error():
    with pytest.raises(ValueError, match="no classes"):
        parse_proposal("I cannot see anything.", 10)


def test_names_that_would_break_the_detector_prompt_are_cleaned():
    assert parse_proposal('[{"name": "S.U.V.", "definition": "x"}]', 5)[0]["name"] == "s u v"


def test_file_round_trip_starts_unapproved(tmp_path):
    path = tmp_path / "c.yaml"
    classes = [{"name": "car", "definition": "A car."}]
    write_class_file(path, "rec_1", classes)
    assert read_class_file(path) == {"approved": False, "classes": classes}


def test_edited_file_becomes_a_new_version(tmp_path, store):
    path = tmp_path / "c.yaml"
    write_class_file(path, "rec_1", [{"name": "car", "definition": "A car."}])
    first = register_classes(store, "rec_1", path)
    assert register_classes(store, "rec_1", path)["class_version_id"] == first["class_version_id"]
    path.write_text(path.read_text().replace("name: car", "name: van"))
    second = register_classes(store, "rec_1", path)
    assert second["class_version_id"] != first["class_version_id"]
    assert len(store.rows("class_versions")) == 2


@pytest.mark.parametrize("text,problem", [
    ("classes: []", "at least one"),
    ("classes: [{name: car}, {name: Car}]", "twice"),
    ("classes: [{definition: x}]", "name"),
    ("hello", "classes"),
])
def test_bad_edits_are_explained(tmp_path, text, problem):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=problem):
        read_class_file(path)


SEEN = {"name": "car", "definition": "A car.", "source": "both",
        "support": {"tiles": 4, "frames": 3}}


def test_source_and_support_are_kept_but_do_not_change_the_version(tmp_path, store):
    path = tmp_path / "c.yaml"
    write_class_file(path, "rec_1", [SEEN])
    assert read_class_file(path)["classes"] == [SEEN]
    first = register_classes(store, "rec_1", path, "run_1")
    write_class_file(path, "rec_1", [{"name": "car", "definition": "A car."}])
    assert register_classes(store, "rec_1", path)["class_version_id"] == first["class_version_id"]


def test_edited_or_approved_files_count_as_made_by_a_person(tmp_path, store):
    path = tmp_path / "c.yaml"
    write_class_file(path, "rec_1", [SEEN])
    register_classes(store, "rec_1", path, "run_1")
    assert not made_by_person(store, "rec_1", path)
    text = path.read_text()
    for old, new in (("name: car", "name: van"), ("approved: false", "approved: true")):
        path.write_text(text.replace(old, new))
        assert made_by_person(store, "rec_1", path)
        register_classes(store, "rec_1", path)
        assert made_by_person(store, "rec_1", path)
