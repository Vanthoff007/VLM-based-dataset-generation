"""Command line: perceptra <command> --help"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi

from perceptra.airsim import is_airsim_folder
from perceptra.classes import read_class_file
from perceptra.config import load_config
from perceptra.evaluate import SIMULATED, evaluate_recordings, format_report, pick_frames
from perceptra.export import SELECTIONS, trace, validate_dataset
from perceptra.fiftyone_export import check_records, open_in_fiftyone
from perceptra.hub import plan_upload, signed_in_user, upload
from perceptra.ingest import VIEWS
from perceptra.pipeline import Pipeline
from perceptra.samples import coco_samples
from perceptra.scorecheck import format_check_report, score_class_check
from perceptra.trial import SOURCES, format_scores, score_held_out, training_samples, write_report

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".ogv"}


def read_notes(path):
    """What clips.yaml says about each clip: its view and, for uploads, its source."""
    return (yaml.safe_load(path.read_text()) if path.is_file() else None) or {}


def find_clips(paths):
    """Clips and AirSim folders with their view tags, taken from clips.yaml beside each clip."""
    clips = []
    for path in map(Path, paths):
        if path.is_dir() and not is_airsim_folder(path):
            found = sorted(p for p in path.iterdir()
                           if p.suffix.lower() in VIDEO_SUFFIXES or is_airsim_folder(p))
            if not found:
                raise ValueError(f"no clips in {path}")
            clips += found
        else:
            clips.append(path)
    tagged = []
    for clip in clips:
        tags = read_notes(clip.parent / "clips.yaml")
        tagged.append((clip, (tags.get(clip.name) or {}).get("view")))
    return tagged


def send(pipe, version_id, notes, repo=None, dry_run=False):
    """Upload one checked dataset to its private Hugging Face repository."""
    folder = pipe.outputs / "datasets" / version_id
    problems = validate_dataset(folder, pipe.store)
    if problems:
        raise ValueError(f"{version_id} failed its checks and was not uploaded: {problems[0]}")
    recording = json.loads((folder / "provenance.json").read_text())["recording"]
    name = recording["file_name"]
    source = (read_notes(Path(notes)).get(name) or {}).get("source")
    preview = pipe.outputs / "previews" / f"{Path(name).stem}_{version_id}.webm"
    plan = plan_upload(folder, source, preview)
    print(f"{'upload':>13}: {len(plan.files)} files, {plan.size / 1e6:.0f} MB, "
          f"licence: {plan.licence or 'NOT RECORDED'}", flush=True)
    if dry_run:
        print(f"{'repository':>13}: {repo or plan.repo_name} (private)\n\n"
              f"{plan.extra['README.md'].decode()}\nDry run: nothing uploaded")
        return
    print(f"{'private page':>13}: {upload(plan, HfApi(), repo)}")


def cmd_upload(pipe, args):
    send(pipe, args.dataset, args.notes, args.repo, args.dry_run)
    return 0


def show(result, keys):
    """Print a finished dataset and return whether its files are sound."""
    for key in keys:
        print(f"{key:>13}: {result[key]}")
    print(f"{'checks':>13}: {'passed' if not result['problems'] else 'FAILED'}")
    for problem in result["problems"][:20]:
        print(f"  - {problem}")
    return not result["problems"]


def quality_line(stats):
    line = f"passed {stats['passed']}, doubtful {stats['doubtful']}"
    if stats["not_examined"]:
        line += f" ({stats['not_examined']} of them could not be examined and count as passed)"
    return line


def cmd_run(pipe, args):
    if args.upload:
        signed_in_user(HfApi())  # find out now, not after an hour of detection
    failed = False
    for clip, view in find_clips(args.clips):
        view = args.view or view
        print(f"\n== {clip.name} (view: {view or 'from the recording, or unknown'})")
        result = pipe.run(clip, view=view, propose_again=args.propose_again)
        print(f"{'quality':>13}: {quality_line(result['quality'])}")
        failed |= not show(result, ("recording_id", "class_file", "dataset", "preview", "labels",
                                    "tracks"))
        if args.upload and not result["problems"]:
            send(pipe, result["dataset_version_id"], clip.parent / "clips.yaml")
    return int(failed)


def cmd_propose(pipe, args):
    for clip, view in find_clips(args.clips):
        recording_id = pipe.ingest(clip, args.view or view)
        pipe.propose(recording_id, args.propose_again)
        print(f"{clip.name}: check and edit {pipe.class_file(recording_id)}")
    return 0


def chosen_tracks(pipe, args):
    """The tracks that a command works on. Says which, since a clip can have several."""
    run = pipe._track_run(args.recording, args.run)
    print(f"{'tracks':>13}: {run['run_id']}, found by {pipe.found_by(run)}")
    return run["run_id"]


def cmd_check(pipe, args):
    stats = pipe.check(args.recording, chosen_tracks(pipe, args))["stats"]
    print(quality_line(stats))
    for name, counts in sorted(stats["per_class"].items()):
        print(f"  {name}: {counts}")
    return 0


def cmd_check_classes(pipe, args):
    stats = pipe.check_classes(args.recording, chosen_tracks(pipe, args))["stats"]
    print(f"passed {stats['passed']}, doubtful {stats['doubtful']}, not checked "
          f"{stats['not_checked']} labels; {stats['questions']} crops shown, "
          f"{stats['unreadable']} answers unreadable")
    for t in stats["tracks"]:
        if t["suggested"] or t["duplicate_of"] is not None:
            print(f"  track {t['track_id']}: {t['class_name']}, looks like "
                  f"{t['suggested'] or t['verdict']}"
                  + (f", same object as track {t['duplicate_of']}"
                     if t["duplicate_of"] is not None else ""))
    print("No label was changed. `check`, `export --labels passed` and `review-export` now use this.")
    return 0


def cmd_export(pipe, args):
    return int(not show(pipe.finish(args.recording, chosen_tracks(pipe, args), args.labels),
                        ("dataset", "preview", "labels")))


def cmd_cross_check(pipe, args):
    stats = pipe.cross_check(args.recording, chosen_tracks(pipe, args))["stats"]
    print(f"the second model agrees with {stats['passed']} labels and not with "
          f"{stats['doubtful']}")
    if not stats["independent"]:
        print("Weak evidence: this model is related to the one that made the labels.")
    return 0


def cmd_mask(pipe, args):
    stats = pipe.mask(args.recording, chosen_tracks(pipe, args))["stats"]
    print(f"{stats['masks']} masks stored, {stats['empty']} labels without one")
    return 0


def cmd_review_export(pipe, args):
    folder = pipe.review_export(args.recording, args.max_frames, chosen_tracks(pipe, args))
    print(f"Follow {folder / 'HOW_TO.txt'} to review {len(list((folder / 'images').iterdir()))} "
          "images in CVAT")
    return 0


def cmd_review_import(pipe, args):
    run = pipe.review_import(args.folder, args.file)
    stats = run["stats"]
    print(", ".join(f"{k} {stats[k]}" for k in ("confirmed", "corrected", "rejected", "added")))
    if stats["images_missing"]:
        print(f"{stats['images_missing']} images are missing from the file and stay unreviewed")
    # The corrections belong to the tracks that were sent out, whatever the settings are by now.
    return int(not show(pipe.finish(run["recording_id"], run["input_runs"][0]),
                        ("dataset", "preview", "labels")))


def cmd_list(pipe, args):
    for r in pipe.store.rows("recordings"):
        kind = "simulated" if r["simulated"] else "real"
        print(f"{r['recording_id']}  {r['file_name']}  {r['width']}x{r['height']}  "
              f"view={r['view'] or 'unknown'}  {kind}")
    for r in pipe.store.rows("runs"):
        vram = f"{r['peak_vram_mb']:.0f} MiB" if r["peak_vram_mb"] else "no GPU"
        print(f"{r['run_id']}  {r['recording_id']}  {r['stage']:<12} {r['model']}  "
              f"{r['duration_s']:.1f} s  {vram}")
    for r in pipe.store.rows("dataset_versions"):
        print(f"{r['dataset_version_id']}  {r['recording_id']}  {r['stats']}")
    return 0


def cmd_trace(pipe, args):
    print(json.dumps(trace(pipe.store, args.dataset, args.label,
                           pipe.dataset_check(args.dataset)), indent=2))
    return 0


def cmd_validate(pipe, args):
    problems = validate_dataset(pipe.outputs / "datasets" / args.dataset, pipe.store)
    print("\n".join(problems) or "no problems found")
    return int(bool(problems))


def cmd_fiftyone(pipe, args):
    checks = check_records(pipe.store, args.dataset, pipe.dataset_check(args.dataset))
    dataset = open_in_fiftyone(pipe.outputs / "datasets" / args.dataset, checks,
                               args.name or args.dataset)
    print(f"{len(dataset)} pictures added; look at them with "
          f"`uv run --extra fiftyone fiftyone app launch {dataset.name}`")
    return 0


def cmd_pick(pipe, args):
    classes = read_class_file(pipe.class_file(args.recording))
    folder = pick_frames(pipe.store, args.recording, pipe.work, args.out, args.count,
                         [c["name"] for c in classes["classes"]])
    print(f"Draw boxes for the images in {folder}, save them as COCO in labels.json,\n"
          "and set reviewed to true for every finished image.")
    return 0


def runs_to_score(pipe, args, stage, current, otherwise=()):
    """One stored run per recording: the one named with --run, else the one of the settings now."""
    named = {}
    for run in (pipe.named_run(stage, run_id) for run_id in args.run):
        if run["recording_id"] in named:
            raise ValueError(f"--run names {run['recording_id']} twice; score its runs one by one")
        named[run["recording_id"]] = run
    ids = args.recordings or list(named) or otherwise
    for recording_id in set(named) - set(ids):
        raise ValueError(f"{named[recording_id]['run_id']} belongs to {recording_id}, which is "
                         "not one of the recordings to score")
    return [named.get(i) or current(i) for i in ids]


def cmd_eval(pipe, args):
    simulated = [r["recording_id"] for r in pipe.store.rows("recordings", simulated=True)]
    runs = runs_to_score(pipe, args, "track", pipe._track_run, simulated)
    if not runs:
        raise ValueError("no simulated recordings; name a recording and give --labels")
    report = evaluate_recordings(pipe.store, runs, args.mapping, args.labels,
                                 pipe.cfg["eval"]["iou"], pipe.cfg["airsim"]["min_object_pixels"])
    report["found_by"] = {run["run_id"]: pipe.found_by(run) for run in runs}
    for run in runs:
        print(f"scored: {run['recording_id']}, tracks {run['run_id']}, found by "
              f"{report['found_by'][run['run_id']]}")
    print("\n" + format_report(report))
    print(f"Class mapping: {args.mapping}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
    return 0


def cmd_score_checks(pipe, args):
    """Score stored class checks. Nothing is asked again, so this needs no GPU."""
    reports = []
    runs = runs_to_score(pipe, args, "class_check", pipe.class_check_run)
    if not runs:
        raise ValueError("name a recording, or a stored class check with --run")
    for run in runs:
        reports.append(score_class_check(pipe.store, run, args.mapping, pipe.cfg["eval"]["iou"],
                                         pipe.cfg["airsim"]["min_object_pixels"]))
        tracks = pipe.named_run("track", run["input_runs"][0])
        print(f"scored: class check {run['run_id']} by {run['model']}, of tracks "
              f"{tracks['run_id']}, found by {pipe.found_by(tracks)}")
        print(SIMULATED)
        print(format_check_report(reports[-1]) + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2))
    return 0


def _training_settings(settings):
    """Without those that only choose the frames or the scoring."""
    only = ("model", "train_share", "gap_share", "lowest_score", "report_score")
    return {k: v for k, v in settings.items() if k not in only}


def cmd_train_files(pipe, args):
    """Train the small detector on labelled pictures from elsewhere."""
    from perceptra.train import train_detector

    names = dict(pair.partition("=")[::2] for pair in args.classes.split(","))
    names = {old: new or old for old, new in names.items()}
    known = {c["name"] for c in json.loads(Path(args.annotations).read_text())["categories"]}
    if missing := sorted(set(names) - known):
        raise ValueError(f"not in {args.annotations}: {', '.join(missing)}. "
                         f"It has: {', '.join(sorted(known))}")
    samples = coco_samples(args.annotations, args.images, names)
    out = pipe.outputs / "models" / args.name
    done = train_detector(samples, sorted(set(names.values())),
                          _training_settings(pipe.cfg["train"]), out)
    print(f"{done['samples']} pictures, {done['steps']} steps in {done['seconds'] / 60:.0f} min, "
          f"peak GPU memory {done['peak_vram_mb']} MiB\n"
          f"To use it: model: rfdetr, weights: {out}, revision: {done['key']}")
    return 0


def cmd_train(pipe, args):
    """Train the small detector on part of each simulated clip and score it on another part."""
    from perceptra.models.rfdetr import RfDetrDetector
    from perceptra.train import train_detector

    settings, out = pipe.cfg["train"], pipe.outputs / "models" / args.name
    samples, names, frames = training_samples(pipe, args.recordings, args.labels, args.mapping,
                                              args.thin)
    done = train_detector(samples, names, _training_settings(settings), out)
    detector = RfDetrDetector({**settings, "weights": str(out), "revision": None,
                               "score": settings["lowest_score"]})
    try:
        scores = score_held_out(pipe, detector, names, args.recordings)
    finally:
        detector.close()
    print(SIMULATED)
    print(f"labels: {args.labels}, frames trained on: {frames}, {done['steps']} steps in "
          f"{done['seconds'] / 60:.0f} min, peak GPU memory {done['peak_vram_mb']} MiB\n")
    print(format_scores(scores))
    write_report(out, {"labels": args.labels, "thin": args.thin, "frames": frames,
                       "scores": scores})
    return 0


def dataset_id(text):
    """Accept outputs/datasets/ds_... as printed by `run`, or only its last part."""
    return Path(text).name


def build_parser():
    parser = argparse.ArgumentParser(prog="perceptra", description=__doc__)
    parser.add_argument("--config", help="YAML file with settings that differ from the defaults")
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name, function, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        return sub

    def add_run(sub):
        sub.add_argument("--run", help="use these stored tracks (run_... from `list`); default: "
                                       "those made with the current settings and class list")

    for name, function, text in (
        ("run", cmd_run, "Turn clips or AirSim folders into checked datasets"),
        ("propose", cmd_propose, "Only propose class lists, for editing before a run"),
    ):
        sub = command(name, function, text)
        sub.add_argument("clips", nargs="+", help="video files, AirSim folders, or a folder of them")
        sub.add_argument("--view", choices=VIEWS, help="overrides the tag in clips.yaml")
        sub.add_argument("--propose-again", action="store_true",
                         help="replace a class file no person has edited or approved; "
                              "the old one is kept as a .bak file")
        if name == "run":
            sub.add_argument("--upload", action="store_true",
                             help="send each checked dataset to a private Hugging Face repository")
    sub = command("check", cmd_check, "Mark the labels of a recording as passed or doubtful")
    sub.add_argument("recording")
    add_run(sub)
    sub = command("check-classes", cmd_check_classes,
                  "Ask a vision-language model what each tracked object is")
    sub.add_argument("recording")
    add_run(sub)
    sub = command("export", cmd_export, "Write a dataset version from the stored labels")
    sub.add_argument("recording")
    add_run(sub)
    sub.add_argument("--labels", choices=SELECTIONS, help="default: export.labels in the settings")
    sub = command("cross-check", cmd_cross_check, "Compare the labels with a second detector")
    sub.add_argument("recording")
    add_run(sub)
    sub = command("mask", cmd_mask, "Store a segmentation mask for every label")
    sub.add_argument("recording")
    add_run(sub)
    sub = command("review-export", cmd_review_export,
                  "Write doubtful labels and their frames as files for CVAT")
    sub.add_argument("recording")
    add_run(sub)
    sub.add_argument("--max-frames", type=int, help="review at most this many frames")
    sub = command("review-import", cmd_review_import,
                  "Read a corrected CVAT file and write a new dataset version")
    sub.add_argument("folder", help="the folder that review-export wrote")
    sub.add_argument("file", help='the task exported as "CVAT for images 1.1", XML or zip')
    command("list", cmd_list, "Show recordings, model runs and dataset versions")
    sub = command("trace", cmd_trace, "Show the frame and model runs behind one exported label")
    sub.add_argument("dataset", type=dataset_id, help="dataset folder or its id")
    sub.add_argument("label", type=int, help="COCO annotation id")
    sub = command("validate", cmd_validate, "Check an exported dataset")
    sub.add_argument("dataset", type=dataset_id, help="dataset folder or its id")
    sub = command("fiftyone", cmd_fiftyone,
                  "Add an exported dataset to FiftyOne (needs the optional extra of that name)")
    sub.add_argument("dataset", type=dataset_id, help="dataset folder or its id")
    sub.add_argument("--name", help="name in FiftyOne; default: the dataset's id")
    sub = command("upload", cmd_upload,
                  "Send a finished dataset to a private Hugging Face repository")
    sub.add_argument("dataset", type=dataset_id, help="dataset folder or its id")
    sub.add_argument("--repo", help="repository name; default: perceptra-<clip name>")
    sub.add_argument("--notes", default="data/raw/clips.yaml",
                     help="clips.yaml with the source and licence of the clip")
    sub.add_argument("--dry-run", action="store_true",
                     help="show what would be sent, without an account or a connection")
    sub = command("pick-frames", cmd_pick, "Copy evenly spaced frames for hand labelling")
    sub.add_argument("recording")
    sub.add_argument("--count", type=int, default=20)
    sub.add_argument("--out", default="hand_labels")
    sub = command("eval", cmd_eval, "Score labels per class and view against ground truth")
    sub.add_argument("recordings", nargs="*", help="default: all simulated recordings")
    sub.add_argument("--run", action="append", default=[],
                     help="score these stored tracks (run_... from `list`), one per recording; "
                          "default: those made with the current settings and class list")
    sub.add_argument("--labels", action="append", default=[], help="hand-labelled COCO file")
    sub.add_argument("--mapping", default="class_mapping.yaml",
                     help="editable file linking proposed names to ground-truth names")
    sub.add_argument("--json", help="also write the full report to this file")
    sub = command("score-checks", cmd_score_checks,
                  "Score stored class checks against simulated ground truth")
    sub.add_argument("recordings", nargs="*", help="needed unless --run names a class check")
    sub.add_argument("--run", action="append", default=[],
                     help="score this stored class check (run_... from `list`), one per recording")
    sub.add_argument("--mapping", default="class_mapping.yaml",
                     help="editable file linking proposed names to ground-truth names")
    sub.add_argument("--json", help="also write the full report, track by track, to this file")
    sub = command("train", cmd_train, "Train a small detector on part of each simulated clip and "
                  "score it on exact labels of another part")
    sub.add_argument("name", help="folder for the model, below outputs/models")
    sub.add_argument("recordings", nargs="+")
    sub.add_argument("--labels", choices=SOURCES, default="ours")
    sub.add_argument("--thin", action="store_true", help="leave out frames that look alike")
    sub.add_argument("--mapping", default="class_mapping.yaml",
                     help="editable file linking proposed names to ground-truth names")
    sub = command("train-files", cmd_train_files,
                  "Train a small detector on pictures with a COCO file")
    sub.add_argument("name", help="folder for the model, below outputs/models")
    sub.add_argument("annotations", help="COCO file")
    sub.add_argument("images", help="folder with the pictures")
    sub.add_argument("--classes", required=True,
                     help="classes to learn, as in the file; old=new gives one another name")
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("perceptra").setLevel(logging.INFO)
    args = build_parser().parse_args(argv)
    try:
        return args.function(Pipeline(load_config(args.config)), args)
    except (ValueError, LookupError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
