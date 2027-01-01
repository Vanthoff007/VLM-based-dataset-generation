"""Compare detectors on simulated clips: same classes, same tiles, exact ground truth.

    python tools/compare_detectors.py owlv2 <recording> ... --json outputs/owlv2.json

The detector in use is taken from the stored run. The other keeps every box above a low score. The
score at which the tracker accepts a box is then chosen for each detector and clip on the first part
of the clip, by the mean F1 over the classes. The results are given for the last part, which the
choice never saw, and also for the limit that is in use now.
"""

import argparse
import json
import logging
import multiprocessing
from collections import defaultdict
from pathlib import Path

import cv2

from perceptra.config import for_view, load_config
from perceptra.detect import detect_recording
from perceptra.evaluate import _object, _simulated_truth, load_mapping, score
from perceptra.pipeline import Pipeline
from perceptra.samples import time_blocks
from perceptra.track import track_recording

LOWEST = 0.05
WORKERS = 6
LIMITS = [round(0.05 * i, 2) for i in range(1, 13)]  # 0.05 to 0.6


def detections(pipe, recording_id, settings, classes):
    """Boxes of one detector, stored as a run of their own so that they are only made once."""
    frames = pipe.store.frames(recording_id, sampled_only=True)

    def work(run_id):
        with pipe._model(pipe._detectors, settings) as model:
            return detect_recording(model, frames, pipe.read, classes, settings, run_id)

    return pipe._stage("second_detect", recording_id, work, settings,
                       prompts=[c.get("prompt", c["name"]) for c in classes])


def _start_worker(frames, folder, found, tracker):
    cv2.setNumThreads(1)
    _track.shared = {f["frame_id"]: cv2.imread(str(folder / f["image_path"])) for f in frames}, \
        frames, found, tracker


def _track(limit):
    images, frames, found, tracker = _track.shared
    rows, _ = track_recording(frames, found, lambda f: images[f["frame_id"]],
                              {**tracker, "high": limit, "new_track": limit}, "trial")
    return limit, rows


def tracked(folder, frames, found, tracker, limits):
    """The labels at each limit. Tracking runs on the processor only, so several run at once.

    The workers are new processes: copies of one that has used the GPU can hang.
    """
    with multiprocessing.get_context("spawn").Pool(
            WORKERS, _start_worker, (frames, folder, found, tracker)) as pool:
        return pool.map(_track, limits, chunksize=1)


def f1(result):
    total = 2 * result["tp"] + result["fp"] + result["fn"]
    return 2 * result["tp"] / total if total else 0.0


def judge(truth, rows, mapping, ids, threshold):
    predicted = defaultdict(list)
    for a in rows:
        if a["class_name"] in mapping:
            predicted[a["frame_id"]].append(_object(a, mapping[a["class_name"]]))
    report = score([(truth[i], predicted[i]) for i in ids], threshold)
    return {name: r for name, r in report.items() if r["truth"] and name in mapping.values()}


def mean_f1(report):
    return sum(map(f1, report.values())) / len(report)


def other_settings(cfg, args):
    if args.other == "owlv2":
        return {k: v for k, v in cfg["cross_check"].items() if k != "iou"}
    report = json.loads((args.weights / "training.json").read_text())
    return {"model": "rfdetr", "weights": str(args.weights), "revision": report["key"],
            "side": report["settings"]["side"], "half_precision": True}


def compare(pipe, recording_id, other, mapping_path):
    store, view = pipe.store, pipe._view(recording_id)
    truth = _simulated_truth(store, recording_id, pipe.cfg["airsim"]["min_object_pixels"])
    iou = pipe.cfg["eval"]["iou"]
    used = store.one("runs", run_id=pipe._track_run(recording_id)["input_runs"][0])
    classes = store.one("class_versions",
                        class_version_id=used["settings"]["class_version_id"])["classes"]
    mapping, _ = load_mapping(mapping_path, [c["name"] for c in classes],
                              {o["class_name"] for f in truth.values() for o in f})
    frames = store.frames(recording_id, sampled_only=True)
    first, last = time_blocks(frames, pipe.cfg["train"]["train_share"],
                              pipe.cfg["train"]["gap_share"])
    tracker = for_view(pipe.cfg["track"], view)
    result = {"recording_id": recording_id, "view": view, "detectors": {}}
    plain = {k: v for k, v in used["settings"].items() if k != "specialist"}
    second = detections(pipe, recording_id, {**plain, **other, "score": LOWEST}, classes)
    for run in (used, second):
        settings = run["settings"]
        limits = [n for n in LIMITS if n >= settings["score"]]
        reports = {}
        for limit, rows in tracked(pipe.work, frames, store.annotations(run["run_id"]), tracker, limits):
            reports[limit] = [judge(truth, rows, mapping, [f["frame_id"] for f in part], iou)
                              for part in (first, last)]
        best = max(limits, key=lambda limit: mean_f1(reports[limit][0]))
        result["detectors"][settings["model"]] = {
            "seconds": run["duration_s"], "peak_vram_mb": run["peak_vram_mb"], "limit": best,
            "first_part": {k: mean_f1(r[0]) for k, r in reports.items()},
            "last_part": reports[best][1], "last_part_mean_f1": mean_f1(reports[best][1]),
            "at_present_limit": reports[tracker["high"]][1],
            "present_mean_f1": mean_f1(reports[tracker["high"]][1])}
    return result


def show(result):
    print(f"\n{result['view']} ({result['recording_id']}), simulated, last part of the clip")
    for name, r in result["detectors"].items():
        print(f"{name}: {r['seconds'] / 60:.0f} min, {r['peak_vram_mb']:.0f} MiB, "
              f"limit {r['limit']}, mean F1 {r['last_part_mean_f1']:.3f} "
              f"(at the present limit {r['present_mean_f1']:.3f})")
        for c, v in r["last_part"].items():
            print(f"  {c:<12}{v['precision'] or 0:>7.2f}{v['recall']:>7.2f}{v['ap50']:>7.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("other", choices=["owlv2", "rfdetr"])
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--weights", type=Path, help="folder of a trained rfdetr model")
    parser.add_argument("--mapping", default="class_mapping.yaml")
    parser.add_argument("--config", type=Path, help="own settings, as for perceptra --config")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pipe, results = Pipeline(load_config(args.config)), []
    for recording_id in args.recordings:
        results.append(compare(pipe, recording_id, other_settings(pipe.cfg, args),
                               args.mapping))
        show(results[-1])
        if args.json:
            args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
