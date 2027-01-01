"""After a setting is switched back, commands must use the run of the settings in force now."""

import json

import pytest
from conftest import write_airsim_frames
from test_classcheck import doubted, wrong_label  # noqa: F401
from test_cli import call
from test_pipeline import moving_clip, pipeline  # noqa: F401

from perceptra.evaluate import _simulated_truth

OTHER = "someone/other-detector"


@pytest.fixture
def switched(pipeline, tmp_path):  # noqa: F811
    """A clip run with the usual detector, then with another, then with the usual one again."""
    clip, usual = moving_clip(tmp_path), pipeline.cfg["detect"]["weights"]
    rec = pipeline.run(clip, view="eye-level")["recording_id"]
    first = pipeline.store.latest_run("track", rec)["run_id"]
    pipeline.cfg["detect"]["weights"] = OTHER
    pipeline.run(clip, view="eye-level")
    second = pipeline.store.latest_run("track", rec)["run_id"]
    pipeline.cfg["detect"]["weights"] = usual
    pipeline.run(clip, view="eye-level")
    assert first != second == pipeline.store.latest_run("track", rec)["run_id"]
    return pipeline, rec, first, second


def newest_dataset(pipe):
    return pipe.store.rows("dataset_versions")[-1]


def test_the_tracks_of_the_settings_in_force_are_chosen(switched):
    pipe, rec, first, second = switched
    assert pipe._track_run(rec)["run_id"] == first
    pipe.cfg["detect"]["weights"] = OTHER
    assert pipe._track_run(rec)["run_id"] == second


def test_settings_without_a_stored_run_are_refused_with_the_runs_there_are(switched):
    pipe, rec, first, second = switched
    pipe.cfg["track"]["min_length"] = 3
    with pytest.raises(LookupError, match="current settings") as error:
        pipe._track_run(rec)
    assert first in str(error.value) and second in str(error.value) and OTHER in str(error.value)
    assert pipe._track_run(rec, second)["run_id"] == second


def test_an_edited_class_list_has_no_tracks_until_the_clip_is_run_again(switched):
    pipe, rec, *_ = switched
    pipe.class_file(rec).write_text("classes: [{name: bus}]\n")
    versions = len(pipe.store.rows("class_versions"))
    with pytest.raises(LookupError, match="current settings"):
        pipe._track_run(rec)
    pipe.class_file(rec).unlink()
    with pytest.raises(LookupError, match="current settings"):
        pipe._track_run(rec)
    assert len(pipe.store.rows("class_versions")) == versions  # looking stores nothing


def test_a_clip_that_was_never_run_and_a_wrong_run_are_named(switched, tmp_path):
    pipe, rec, *_ = switched
    other = pipe.ingest(write_airsim_frames(tmp_path / "sim"))
    with pytest.raises(LookupError, match="no stored tracks yet"):
        pipe._track_run(other)
    detect = pipe.store.latest_run("detect", rec)["run_id"]
    with pytest.raises(LookupError, match=f"{detect} is not a stored track run of {rec}"):
        pipe._track_run(rec, detect)


@pytest.mark.parametrize("command", ["check", "export", "review-export"])
def test_commands_say_which_tracks_they_use_and_take_a_named_run(switched, capsys, command):
    pipe, rec, first, second = switched
    pipe.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    capsys.readouterr()
    assert call(pipe, command, rec) == 0
    out = capsys.readouterr().out
    assert first in out and pipe.cfg["detect"]["weights"] in out and second not in out
    assert call(pipe, command, rec, "--run", second) == 0
    out = capsys.readouterr().out
    assert second in out and OTHER in out


def test_export_writes_the_named_tracks(switched):
    pipe, rec, first, second = switched
    call(pipe, "export", rec, "--labels", "passed")
    assert newest_dataset(pipe)["track_run_id"] == first
    call(pipe, "export", rec, "--labels", "passed", "--run", second)
    assert newest_dataset(pipe)["track_run_id"] == second


def test_a_review_goes_back_to_the_tracks_it_was_made_from(switched):
    pipe, rec, first, _ = switched
    pipe.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    call(pipe, "review-export", rec)
    folder = next((pipe.outputs / "review").iterdir())
    pipe.cfg["detect"]["weights"] = OTHER  # changed between sending and reading the review
    assert call(pipe, "review-import", str(folder), str(folder / "annotations.xml")) == 0
    version = newest_dataset(pipe)
    assert version["track_run_id"] == first and version["stats"]["reviewed"] == 8


def test_a_class_check_with_other_settings_has_no_say(wrong_label, caplog):  # noqa: F811
    pipe, first = wrong_label
    rec = first["recording_id"]
    asked = pipe.check_classes(rec)
    assert asked["run_id"] in pipe.check(rec)["input_runs"]
    pipe.cfg["class_check"]["max_new_tokens"] += 1
    assert asked["run_id"] not in pipe.check(rec)["input_runs"]
    assert "other settings" in caplog.text
    with pytest.raises(LookupError, match="check-classes"):
        call(pipe, "score-checks", rec)
    with pytest.raises(ValueError, match="name a recording"):
        call(pipe, "score-checks")


def test_a_dataset_shows_the_check_it_was_made_with(switched):
    pipe, rec, *_ = switched
    call(pipe, "export", rec, "--labels", "passed")
    version = newest_dataset(pipe)["dataset_version_id"]
    used = pipe.check(rec)["run_id"]
    pipe.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    assert pipe.check(rec)["run_id"] != used
    assert pipe.dataset_check(version) == used


def test_a_dataset_with_all_labels_shows_the_check_of_the_settings_in_force(switched):
    pipe, rec, *_ = switched
    version = pipe.finish(rec)["dataset_version_id"]
    usual = pipe.check(rec)["run_id"]
    kept = dict(pipe.cfg["check"])
    pipe.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    pipe.check(rec)
    pipe.cfg["check"] = kept
    assert pipe.dataset_check(version) == usual


@pytest.fixture
def simulated(pipeline, tmp_path):  # noqa: F811
    folder = write_airsim_frames(tmp_path / "sim", frames=5)
    return pipeline, folder, pipeline.run(folder)["recording_id"]


def test_eval_scores_the_run_of_the_settings_in_force_and_names_it(simulated, tmp_path, capsys):
    pipe, folder, rec = simulated
    first, usual = pipe._track_run(rec)["run_id"], pipe.cfg["detect"]["weights"]
    pipe.cfg["detect"]["weights"] = OTHER
    pipe.run(folder)
    second = pipe._track_run(rec)["run_id"]
    pipe.cfg["detect"]["weights"] = usual
    pipe.run(folder)
    rest = ["--mapping", str(tmp_path / "m.yaml"), "--json", str(tmp_path / "r.json")]
    capsys.readouterr()

    for arguments, run, detector in (([], first, usual), ([rec], first, usual),
                                     (["--run", second], second, OTHER),
                                     ([rec, "--run", second], second, OTHER)):
        assert call(pipe, "eval", *arguments, *rest) == 0
        assert f"{run}, found by {detector}" in capsys.readouterr().out
        group = json.loads((tmp_path / "r.json").read_text())["groups"][0]
        assert group["track_runs"] == [run]


def test_eval_refuses_runs_that_do_not_fit(simulated, tmp_path):
    pipe, _, rec = simulated
    run = pipe._track_run(rec)["run_id"]
    rest = ["--mapping", str(tmp_path / "m.yaml")]
    with pytest.raises(LookupError, match="run_nothing"):
        call(pipe, "eval", "--run", "run_nothing", *rest)
    with pytest.raises(ValueError, match="belongs to"):
        call(pipe, "eval", "rec_else", "--run", run, *rest)
    with pytest.raises(ValueError, match="twice"):
        call(pipe, "eval", "--run", run, "--run", run, *rest)
    pipe.cfg["track"]["min_length"] = 3
    with pytest.raises(LookupError, match="current settings"):
        call(pipe, "eval", *rest)


def test_exact_boxes_follow_the_size_limit_in_force(simulated):
    pipe, folder, rec = simulated
    usual = pipe.cfg["airsim"]["min_object_pixels"]

    def small(limit=None):
        return sum(o["small"] for f in _simulated_truth(pipe.store, rec, limit).values() for o in f)

    before = small(usual)
    pipe.cfg["airsim"]["min_object_pixels"] = 10_000
    pipe.ingest(folder)
    assert small() == small(10_000) > before == small(usual)
    with pytest.raises(LookupError, match="min_object_pixels"):
        small(77)
