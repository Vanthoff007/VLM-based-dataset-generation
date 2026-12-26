"""The review round trip with files as CVAT writes them. CVAT itself is not needed."""
import json
import xml.etree.ElementTree as ET
import zipfile

import pytest
from test_export import add_check, export, tracked  # noqa: F401

from perceptra.config import load_config
from perceptra.export import trace, validate_dataset
from perceptra.review import current_labels, export_review, import_review

SETTINGS = {**load_config(None)["review"], "passed_sample": 0.0}


@pytest.fixture
def review(tracked, store, tmp_path):  # noqa: F811
    """Labels t1, t2 and t9 are doubtful and exported; the others are not shown."""
    add_check(store, tracked[0], doubtful={1, 2, 9})
    return make(store, tracked[1], tmp_path)


def make(store, work, tmp_path, **changes):
    return export_review(store, work, tmp_path / "review", "rt", "rc", {**SETTINGS, **changes})


def edited(folder, tmp_path, change=lambda root: None, name="corrected.xml"):
    """Load the exported file, change it as a person would in CVAT, and save it."""
    root = ET.parse(folder / "annotations.xml").getroot()
    change(root)
    path = tmp_path / name
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return path


def boxes(root):
    return root.findall("image/box")


def add_box(image, label, x1, y1, x2, y2, perceptra_id=""):
    box = ET.SubElement(image, "box", label=label, source="manual", occluded="0", z_order="0",
                        xtl=str(x1), ytl=str(y1), xbr=str(x2), ybr=str(y2))
    ET.SubElement(box, "attribute", name="perceptra_id").text = perceptra_id


def by_kind(store, run):
    found = {}
    for a in store.annotations(run["run_id"]):
        found.setdefault(a["kind"].removeprefix("review_"), []).append(a)
    return found


def test_only_doubtful_labels_and_their_frames_are_exported(review):
    root = ET.parse(review / "annotations.xml").getroot()
    assert root.findtext("version") == "1.1"
    shown = [b.find("attribute[@name='perceptra_id']").text for b in boxes(root)]
    assert shown == ["t1", "t2", "t9"]
    assert "short" in boxes(root)[0].find("attribute[@name='perceptra_note']").text
    names = [i.get("name") for i in root.findall("image")]
    assert names == sorted(names) and len(names) == 3
    assert {p.name for p in (review / "images").iterdir()} == set(names)


def test_the_label_file_has_every_class_with_text_attributes(review):
    labels = json.loads((review / "labels.json").read_text())
    assert [x["name"] for x in labels] == ["bus", "car"]
    for attribute in labels[0]["attributes"]:
        assert attribute["input_type"] == "text" and attribute["values"] == [""]
        assert attribute["mutable"] is False


def test_the_sample_of_passed_labels_is_repeatable(tracked, store, tmp_path):  # noqa: F811
    add_check(store, tracked[0], doubtful={1})
    status = []
    for _ in range(2):
        folder = make(store, tracked[1], tmp_path, passed_sample=0.3)
        manifest = json.loads((folder / "review.json").read_text())
        status.append({k: v for i in manifest["images"].values() for k, v in i["labels"].items()})
    assert status[0] == status[1]
    assert sorted(status[0].values()) == ["doubtful", "passed", "passed", "passed"]


def test_the_number_of_frames_can_be_limited(tracked, store, tmp_path):  # noqa: F811
    add_check(store, tracked[0], doubtful=set(range(10)))
    folder = make(store, tracked[1], tmp_path, max_frames=4)
    assert len(list((folder / "images").iterdir())) == 4


def test_an_unchanged_file_confirms_every_label_it_shows(review, store, tmp_path):
    run = import_review(store, review, edited(review, tmp_path), SETTINGS)
    assert run["stats"]["confirmed"] == 3
    assert {a["parent_id"] for a in by_kind(store, run)["confirmed"]} == {"t1", "t2", "t9"}
    labels, reviews = current_labels(store, "rt")
    assert len(labels) == 10 and reviews == [run["run_id"]]


def test_corrections_become_new_records_that_name_what_they_replace(review, store, tmp_path):
    before = store.annotations("rt")

    def person(root):
        first, second, third = boxes(root)
        first.set("label", "bus")
        second.set("xtl", "14.00")
        image = root.findall("image")[2]
        image.remove(third)
        add_box(image, "car", 40, 30, 60, 45)

    run = import_review(store, review, edited(review, tmp_path, person), SETTINGS)
    kinds = by_kind(store, run)
    assert {k: v for k, v in run["stats"].items() if k in kinds} == {
        "corrected": 2, "rejected": 1, "added": 1}
    corrected = {a["parent_id"]: a for a in kinds["corrected"]}
    assert corrected["t1"]["class_name"] == "bus" and corrected["t2"]["x1"] == 14
    assert corrected["t1"]["track_id"] == 4 and corrected["t1"]["score"] is None
    assert kinds["rejected"][0]["parent_id"] == "t9"
    assert kinds["added"][0]["parent_id"] is None
    assert store.annotations("rt") == before
    ids = {a["annotation_id"] for a in current_labels(store, "rt")[0]}
    assert len(ids) == 10 and not ids & {"t1", "t2", "t9"}
    assert run["stats"]["by_status"]["doubtful"] == {"confirmed": 0, "corrected": 2, "rejected": 1}


def test_the_next_dataset_version_holds_the_corrections(review, tracked, store, tmp_path):  # noqa: F811
    before, _ = export(tracked, store, tmp_path)

    def person(root):
        boxes(root)[0].set("label", "bus")
        root.findall("image")[1].remove(boxes(root)[1])

    run = import_review(store, review, edited(review, tmp_path, person), SETTINGS)
    version, folder = export(tracked, store, tmp_path)
    assert version != before and validate_dataset(folder, store) == []
    kept = store.dataset_annotations(version)
    assert len(kept) == 9 and sum(a["class_name"] == "bus" for a in kept) == 1
    info = json.loads((folder / "provenance.json").read_text())
    assert info["dataset"]["reviewed_labels"] == 2
    assert run["run_id"] in [r["run_id"] for r in info["runs"]]
    number = next(r["coco_annotation_id"] for r in store.rows(
        "dataset_labels", dataset_version_id=version)
        if r["annotation_id"] in {a["annotation_id"] for a in kept if a["class_name"] == "bus"})
    assert [r["stage"] for r in trace(store, version, number)["runs"]] == [
        "review", "track", "detect"]


def test_labels_a_person_has_seen_count_as_passed(review, tracked, store, tmp_path):  # noqa: F811
    import_review(store, review, edited(review, tmp_path), SETTINGS)
    version, _ = export(tracked, store, tmp_path, labels="passed", check_run_id="rc")
    assert len(store.dataset_annotations(version)) == 10


def test_a_copied_box_does_not_replace_the_original(review, store, tmp_path):
    def person(root):
        image = root.find("image")
        add_box(image, "car", 40, 30, 60, 45, perceptra_id="t1")
        add_box(root.findall("image")[1], "car", 40, 30, 60, 45, perceptra_id="t1")

    run = import_review(store, review, edited(review, tmp_path, person), SETTINGS)
    assert run["stats"]["confirmed"] == 3 and run["stats"]["added"] == 2


def test_a_box_drawn_over_a_label_that_was_not_shown_replaces_it(tracked, store, tmp_path):  # noqa: F811
    add_check(store, tracked[0], doubtful={3})
    hidden = {**store.annotations("rt")[3], "annotation_id": "t3b", "x1": 40.0, "x2": 60.0,
              "track_id": 5}
    hidden.pop("created_at")
    store.append("annotations", [hidden])
    store.append("quality_checks", [{"check_id": "x", "annotation_id": "t3b", "run_id": "rc",
                                     "recording_id": tracked[0], "status": "passed",
                                     "reasons": []}])
    folder = make(store, tracked[1], tmp_path)
    run = import_review(store, folder, edited(
        folder, tmp_path, lambda r: add_box(r.find("image"), "car", 41, 5, 61, 25)), SETTINGS)
    assert by_kind(store, run)["corrected"][0]["parent_id"] == "t3b"
    assert len(current_labels(store, "rt")[0]) == 11


def test_a_newer_import_of_the_same_task_replaces_the_older_one(review, store, tmp_path):
    first = edited(review, tmp_path, lambda r: boxes(r)[0].set("label", "bus"), "1.xml")
    second = edited(review, tmp_path, name="2.xml")

    def buses():
        return sum(a["class_name"] == "bus" for a in current_labels(store, "rt")[0])

    a = import_review(store, review, first, SETTINGS)
    assert buses() == 1
    assert import_review(store, review, first, SETTINGS)["run_id"] == a["run_id"]
    import_review(store, review, second, SETTINGS)
    assert buses() == 0
    import_review(store, review, first, SETTINGS)
    assert buses() == 1


def test_a_second_round_leaves_out_labels_a_person_has_seen(review, tracked, store, tmp_path):  # noqa: F811
    import_review(store, review, edited(review, tmp_path), SETTINGS)
    with pytest.raises(ValueError, match="nothing to review"):
        make(store, tracked[1], tmp_path)
    later = make(store, tracked[1], tmp_path, passed_sample=1.0)
    import_review(store, later, edited(later, tmp_path, name="later.xml"), SETTINGS)
    assert len(current_labels(store, "rt")[1]) == 2
    with pytest.raises(ValueError, match="later review"):
        import_review(store, review, edited(
            review, tmp_path, lambda r: boxes(r)[0].set("label", "bus")), SETTINGS)


def test_a_zip_and_an_image_that_is_missing_from_the_file(review, store, tmp_path):
    xml = edited(review, tmp_path, lambda root: root.remove(root.findall("image")[0]))
    archive = tmp_path / "task.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(xml, "annotations.xml")
    run = import_review(store, review, archive, SETTINGS)
    assert run["stats"]["confirmed"] == 2 and run["stats"]["images_missing"] == 1
    assert len(current_labels(store, "rt")[0]) == 10  # nobody saw it, so nothing was rejected


@pytest.mark.parametrize(("change", "message"), [
    (lambda r: boxes(r)[0].set("label", "tram"), "tram"),
    (lambda r: boxes(r)[0].set("xtl", "far left"), "coordinates"),
    (lambda r: boxes(r)[0].set("xtl", "nan"), "coordinates"),
    (lambda r: boxes(r)[0].set("xbr", "1"), "coordinates"),
    (lambda r: boxes(r)[0].set("rotation", "30"), "rotated"),
    (lambda r: ET.SubElement(r.find("image"), "polygon", label="car"), "polygon"),
    (lambda r: ET.SubElement(r, "track", label="car"), "track"),
    (lambda r: r.find("image").set("name", "other.png"), "other.png"),
    (lambda r: boxes(r)[0].find("attribute").__setattr__("text", "zzz"), "zzz"),
])
def test_files_that_do_not_fit_are_refused_whole(review, store, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        import_review(store, review, edited(review, tmp_path, change), SETTINGS)
    assert store.rows("runs", stage="review") == []


def test_unsafe_or_broken_xml_is_refused(review, store, tmp_path):
    path = tmp_path / "bad.xml"
    path.write_text('<!DOCTYPE a [<!ENTITY b "bb">]><annotations>&b;</annotations>')
    with pytest.raises(ValueError, match="DOCTYPE"):
        import_review(store, review, path, SETTINGS)
    path.write_text("<annotations>")
    with pytest.raises(ValueError, match="not valid XML"):
        import_review(store, review, path, SETTINGS)
    path.write_bytes((review / "annotations.xml").read_bytes())
    with pytest.raises(ValueError, match="larger than"):
        import_review(store, review, path, {**SETTINGS, "max_file_mb": 0.0001})
