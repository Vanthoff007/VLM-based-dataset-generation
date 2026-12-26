import pytest
from conftest import write_airsim, write_video
from test_pipeline import moving_clip, pipeline  # noqa: F401

from perceptra.cli import build_parser, find_clips, main


def test_view_tags_come_from_the_file_beside_the_clips(tmp_path):
    write_video(tmp_path / "a.mp4", [0, 100])
    write_video(tmp_path / "b.mp4", [0, 100])
    write_airsim(tmp_path / "sim")
    (tmp_path / "SOURCES.md").write_text("not a clip")
    (tmp_path / "clips.yaml").write_text("a.mp4:\n  view: top-down\n")

    found = {clip.name: view for clip, view in find_clips([tmp_path])}

    assert found == {"a.mp4": "top-down", "b.mp4": None, "sim": None}


def test_a_folder_without_clips_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no clips"):
        find_clips([tmp_path])


def test_errors_are_one_line_and_give_a_failing_exit_code(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert main(["run", "missing.mp4"]) == 1
    assert capsys.readouterr().err.startswith("error: missing.mp4 is neither")


def test_a_dataset_can_be_named_by_its_folder_or_its_id():
    parser = build_parser()
    for given in ("ds_1", "outputs/datasets/ds_1", "outputs/datasets/ds_1/"):
        assert parser.parse_args(["validate", given]).dataset == "ds_1"
        assert parser.parse_args(["trace", given, "3"]).dataset == "ds_1"


def call(pipe, *argv):
    args = build_parser().parse_args(list(argv))
    return args.function(pipe, args)


def test_check_and_passed_only_export_from_the_command_line(pipeline, tmp_path, capsys):  # noqa: F811
    rec = pipeline.run(moving_clip(tmp_path), view="eye-level")["recording_id"]
    capsys.readouterr()

    assert call(pipeline, "check", rec) == 0
    out = capsys.readouterr().out
    assert "passed 8, doubtful 0" in out
    assert "8 of them could not be examined" in out  # the size check needs a view from above
    assert call(pipeline, "export", rec, "--labels", "passed") == 0
    assert "ds_" in capsys.readouterr().out
    assert len(pipeline.store.rows("dataset_versions")) == 2


def test_a_review_goes_out_and_comes_back_into_a_new_dataset_version(pipeline, tmp_path, capsys):  # noqa: F811
    pipeline.cfg["check"] |= {"use": ["short"], "short_labels": 20}
    rec = pipeline.run(moving_clip(tmp_path), view="eye-level")["recording_id"]

    assert call(pipeline, "review-export", rec, "--max-frames", "3") == 0
    folder = next((pipeline.outputs / "review").iterdir())
    assert str(folder) in capsys.readouterr().out
    xml = tmp_path / "corrected.xml"
    text = (folder / "annotations.xml").read_text()
    image = text[text.rindex("<image"):text.rindex("</annotations>")]
    box = image[image.index("<box"):image.rindex("</box>") + len("</box>")]
    added = '<box label="car" xtl="1" ytl="1" xbr="9" ybr="9" />'
    xml.write_text(text.replace(box, added))

    assert call(pipeline, "review-import", str(folder), str(xml)) == 0
    out = capsys.readouterr().out
    assert "confirmed 2, corrected 0, rejected 1, added 1" in out
    assert "checks: passed" in out
    assert len(pipeline.store.rows("dataset_versions")) == 2
