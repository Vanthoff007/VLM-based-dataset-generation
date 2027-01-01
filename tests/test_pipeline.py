"""The whole pipeline with small stand-ins in place of the two large models."""
import numpy as np
import pytest
from conftest import write_airsim, write_video

from perceptra.config import load_config
from perceptra.pipeline import Pipeline
from perceptra.tiling import Box

CALLS = {"propose": 0, "detect": 0}


class FakeModel:
    """Sees a car in every picture."""

    def __init__(self, settings):
        CALLS["propose"] += 1

    def ask(self, image, prompt):
        return '[{"name": "car", "definition": "A car."}]'

    def close(self):
        pass


class FakeDetector(FakeModel):
    def __init__(self, settings):
        pass

    def detect(self, images, prompts):
        CALLS["detect"] += len(images)
        found = []
        for image in images:
            ys, xs = np.where(image.max(axis=2) > 150)
            found.append([Box(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9, prompts[0])]
                         if len(xs) > 20 else [])
        return found


@pytest.fixture
def pipeline(tmp_path):
    CALLS.update(propose=0, detect=0)
    cfg = load_config(None)
    cfg["paths"] = {"work": str(tmp_path / "work"), "outputs": str(tmp_path / "outputs"),
                    "classes": str(tmp_path / "classes")}
    cfg["sample_fps"] = None
    cfg["track"]["min_length"] = 2
    return Pipeline(cfg, vlms={"qwen": FakeModel}, detectors={"llmdet": FakeDetector})


def bright_square(i):
    img = np.full((96, 128, 3), 30, np.uint8)
    img[30:60, 10 + 4 * i : 50 + 4 * i] = 230
    return img


def test_video_to_dataset_and_second_run_uses_the_cache(pipeline, tmp_path):
    clip = write_video(tmp_path / "a.mp4", [i * 50 for i in range(8)], 128, 96, bright_square)
    first = pipeline.run(clip, view="eye-level")
    assert first["problems"] == [] and first["labels"] == {"car": 8} and first["tracks"] == 1
    assert (first["preview"]).stat().st_size > 0
    calls = dict(CALLS)
    assert pipeline.run(clip, view="eye-level")["dataset_version_id"] == first["dataset_version_id"]
    assert CALLS == calls


def test_editing_the_class_file_reruns_detection_but_not_the_proposal(pipeline, tmp_path):
    clip = write_video(tmp_path / "a.mp4", [i * 50 for i in range(8)], 128, 96, bright_square)
    first = pipeline.run(clip, view="eye-level")
    first["class_file"].write_text("approved: true\nclasses: [{name: van}]\n")
    second = pipeline.run(clip, view="eye-level")
    assert second["labels"] == {"van": 8}
    assert CALLS["propose"] == 1
    assert second["dataset_version_id"] != first["dataset_version_id"]


def test_proposing_again_replaces_only_a_list_no_person_has_touched(pipeline, tmp_path):
    clip = write_video(tmp_path / "a.mp4", [i * 50 for i in range(8)], 128, 96, bright_square)
    rec = pipeline.ingest(clip, "eye-level")
    pipeline.propose(rec)
    path = pipeline.class_file(rec)
    pipeline.propose(rec, again=True)
    assert len(list(path.parent.glob("*.bak"))) == 1
    edited = path.read_text().replace("name: car", "name: van")
    path.write_text(edited)
    version = pipeline.propose(rec, again=True)
    assert path.read_text() == edited and version["classes"][0]["name"] == "van"
    assert len(list(path.parent.glob("*.bak"))) == 1


def test_top_down_clips_are_tiled(pipeline, tmp_path):
    pipeline.cfg["detect"]["tile_size"] = 80
    clip = write_video(tmp_path / "a.mp4", [0, 50], 128, 96, bright_square)
    pipeline.run(clip, view="top-down")
    assert CALLS["detect"] == 2 * (4 + 1)  # four tiles and one full frame each


def test_a_clip_with_nothing_in_it_still_exports(pipeline, tmp_path):
    clip = write_video(tmp_path / "a.mp4", [0, 50, 100])
    result = pipeline.run(clip, view=None)
    assert result["labels"] == {} and result["problems"] == []


def test_airsim_folder_runs_through_the_same_entry_point(pipeline, tmp_path):
    result = pipeline.run(write_airsim(tmp_path / "sim"), view=None)
    row = pipeline.store.one("recordings", recording_id=result["recording_id"])
    assert row["simulated"] and row["view"] == "top-down"
    assert result["problems"] == []


def moving_clip(tmp_path):
    return write_video(tmp_path / "a.mp4", [i * 50 for i in range(8)], 128, 96, bright_square)


def test_a_run_checks_the_labels_without_changing_them(pipeline, tmp_path):
    pipeline.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    result = pipeline.run(moving_clip(tmp_path), view="eye-level")
    assert result["quality"]["doubtful"] == 8 and result["quality"]["passed"] == 0
    assert result["labels"] == {"car": 8}  # by default doubtful labels are still exported
    track = pipeline.store.latest_run("track", result["recording_id"])
    check = pipeline.store.latest_run("check", result["recording_id"])
    assert check["input_runs"][0] == track["run_id"]
    records = pipeline.store.checks(check["run_id"])
    assert set(records) == {a["annotation_id"] for a in pipeline.store.annotations(track["run_id"])}
    assert {r["status"] for r in records.values()} == {"doubtful"}


def test_changed_thresholds_give_a_new_check_run_beside_the_old_one(pipeline, tmp_path):
    rec = pipeline.run(moving_clip(tmp_path), view="eye-level")["recording_id"]
    pipeline.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    pipeline.check(rec)
    runs = pipeline.store.rows("runs", stage="check")
    assert [r["stats"]["doubtful"] for r in runs] == [0, 8]


def test_exporting_only_passed_labels(pipeline, tmp_path):
    pipeline.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    first = pipeline.run(moving_clip(tmp_path), view="eye-level")
    result = pipeline.finish(first["recording_id"], labels="passed")
    assert result["dataset_version_id"] != first["dataset_version_id"]
    assert result["labels"] == {} and result["problems"] == []


def test_views_from_above_show_the_model_several_frames_at_once(pipeline, tmp_path):
    pictures, sides = [], set()
    pipeline.cfg["propose"]["together"]["image_side"] = 100

    class Seer(FakeModel):
        def ask(self, image, prompt):
            pictures.append(len(image) if isinstance(image, list) else 1)
            sides.update(max(i.shape[:2]) for i in image if isinstance(image, list))
            return super().ask(image, prompt)

    pipeline._vlms = {"qwen": Seer}
    clip = write_video(tmp_path / "a.mp4", [i * 50 for i in range(8)], 128, 96, bright_square)
    version = pipeline.propose(pipeline.ingest(clip, "top-down"))
    assert pictures == [4] and sides == {100} and [c["name"] for c in version["classes"]] == ["car"]
    pipeline.propose(pipeline.ingest(write_video(
        tmp_path / "b.mp4", [i * 50 for i in range(8)], 128, 96, bright_square), "eye-level"))
    assert set(pictures[1:]) == {1}
