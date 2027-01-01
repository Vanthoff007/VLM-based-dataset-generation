"""Score the detectors, with and without the class check, on outside labelled sets.

    python tools/benchmark.py auair --json outputs/auair.json

The sets are downloaded by hand into data/bench (docs/benchmark.md says from where). Each is stored
apart from your own clips, in outputs/bench. The class list, the frames, the class names and every
setting were fixed before anything was scored, and nothing is tuned on these frames.
"""

import argparse
import copy
import json
import logging
from pathlib import Path

import yaml

from perceptra.benchmark import read_auair, read_drashti, read_udacity, score_arm, store_clip
from perceptra.classcheck import suggestions
from perceptra.classes import register_classes
from perceptra.config import for_view, load_config
from perceptra.pipeline import Pipeline

VEHICLES = ("car", "truck", "bus", "motorcycle")  # what the drone-photo detector knows
DATA = Path("data/bench")
SETS = {
    "auair": {"clips": lambda: read_auair(DATA / "auair/dl/ann.zip", DATA / "auair/dl/data.zip", 40),
              "labelled": ("person", "car", "van", "truck", "bus", "motorcycle", "bicycle"),
              "ways": ("as_labelled", "van_as_car"), "video": True},
    "udacity": {"clips": lambda: read_udacity(DATA / "udacity/data.tar.gz", 6, 30),
                "labelled": ("person", "car", "van", "truck"),
                "ways": ("van_as_car",), "video": True},  # its vans are labelled as cars
    "drashti": {"clips": lambda: [read_drashti(DATA / "drashti/test_original.zip",
                                               DATA / "drashti/images")],
                "labelled": ("car", "van", "truck", "bus", "motorcycle"),
                "ways": ("as_labelled", "van_as_car"), "video": False},
}
SAME = {"as_labelled": {}, "van_as_car": {"van": "car"}}
DETECTORS = ("llmdet", "owlv2", "rfdetr", "common")  # common: public weights, no training


def settings_for(cfg, detector, view, work):
    """The normal settings, with this detector for every class it knows."""
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["work"] = str(work)
    cfg["detect"]["specialist"]["views"] = [view] if detector == "rfdetr" else []
    cfg["detect"]["common"]["views"] = [view] if detector == "common" else []
    if detector == "owlv2":
        cfg["detect"]["by_view"][view] = {k: v for k, v in cfg["cross_check"].items()
                                          if k != "iou"}
    return cfg


def class_list(cfg, detector, folder):
    road = next(s for s in cfg["propose"]["starter_lists"] if s["scene"] == "road")["classes"]
    if detector == "rfdetr":
        road = [c for c in road if c["name"] in VEHICLES]
    path = folder / f"classes_{len(road)}.yaml"
    path.write_text(yaml.safe_dump({"approved": True, "classes": road}))
    return path


def label(pipe, recording_id, classes, video):
    """Labels as the pipeline makes them: tracks in a video, sure boxes in single pictures."""
    version = register_classes(pipe.store, recording_id, classes)
    run = pipe.detect(recording_id, version)
    if video:
        return run, pipe.track(recording_id, run["run_id"])
    return run, None


def sure(rows, limit):
    return [{**a, "track_id": i} for i, a in enumerate(rows) if a["score"] >= limit]


def checked(pipe, recording_id, track_run):
    run = pipe.check_classes(recording_id, track_run["run_id"])
    rows = pipe.store.rows("quality_checks", run_id=run["run_id"])
    return {"status": {r["annotation_id"]: r["status"] for r in rows},
            "suggested": suggestions(run), "questions": run["stats"]["questions"]}


def run_arm(pipe, recordings, detector, chosen, with_check):
    view = pipe._view(recordings[0])
    limit = for_view(pipe.cfg["track"], view)["high"]
    file = class_list(pipe.cfg, detector, pipe.work)
    labels, checks, seconds, memory = {}, {}, 0.0, 0.0
    for recording_id in recordings:
        run, tracks = label(pipe, recording_id, file, chosen["video"])
        seconds += run["duration_s"]
        memory = max(memory, run["peak_vram_mb"] or 0)
        labels[recording_id] = pipe.store.annotations(tracks["run_id"]) if tracks \
            else sure(pipe.store.annotations(run["run_id"]), limit)
        if with_check and tracks:
            checks[recording_id] = checked(pipe, recording_id, tracks)
    frames = sum(len(pipe.store.frames(r, sampled_only=True)) for r in recordings)
    known = VEHICLES + ("van",) if detector == "rfdetr" else chosen["labelled"]
    return {"detector": detector, "frames": frames, "seconds_per_frame": seconds / frames,
            "peak_vram_mb": memory, "questions": sum(c["questions"] for c in checks.values()),
            "scores": {way: score_arm(
                pipe.store, labels, [c for c in chosen["labelled"] if c in known],
                pipe.cfg["eval"]["iou"], checks=checks, same=SAME[way],
                same_iou=pipe.cfg["class_check"]["duplicate_iou"]) for way in chosen["ways"]}}


def show(result):
    print(f"\n{result['detector']}: {result['frames']} frames, "
          f"{result['seconds_per_frame']:.2f} s and up to {result['peak_vram_mb']:.0f} MiB each")
    for way, versions in result["scores"].items():
        for version, report in versions.items():
            print(f"  {way}, {version}")
            for name, r in report.items():
                print(f"    {name:<12}{r['truth']:>6}{r['tp']:>6}{r['fp']:>6}"
                      f"{r['precision'] or 0:>7.3f}{r['recall'] or 0:>7.3f}"
                      + (f"{r['ap50']:>7.3f}" if r.get("ap50") is not None else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", choices=SETS)
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=DETECTORS)
    parser.add_argument("--no-class-check", action="store_true")
    parser.add_argument("--config", type=Path, help="own settings, as for perceptra --config")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg, chosen = load_config(args.config), SETS[args.set]
    work = Path(cfg["paths"]["outputs"]) / "bench" / args.set
    work.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(settings_for(cfg, "llmdet", "unknown", work))
    recordings = [store_clip(pipe.store, pipe.work, c) for c in chosen["clips"]()]
    results = []
    for detector in args.detectors:
        arm = Pipeline(settings_for(cfg, detector, pipe._view(recordings[0]), work))
        results.append(run_arm(arm, recordings, detector, chosen, not args.no_class_check))
        show(results[-1])
        if args.json:
            args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
