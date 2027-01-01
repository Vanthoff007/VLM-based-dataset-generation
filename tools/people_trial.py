"""Train the top-down detector on people as well, and judge it by a rule fixed beforehand.

    python tools/people_trial.py train people-trial
    python tools/people_trial.py held-out people-trial
    python tools/people_trial.py judge people-trial --recording rec_...

`judge` runs the normal pipeline on one real clip that no training has seen, once with the detector
in use and once with the new one. Settings, sets and the rule are in configs/people_from_above.yaml.
"""

import argparse
import copy
import json
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from perceptra.benchmark import score_arm
from perceptra.classes import register_classes
from perceptra.config import load_config
from perceptra.evaluate import score
from perceptra.mixed import clip_of, mixed_samples, verdict
from perceptra.models.rfdetr import RfDetrDetector
from perceptra.pipeline import Pipeline
from perceptra.train import train_detector
from perceptra.trial import _found

PLAN = Path("configs/people_from_above.yaml")
ONLY_SCORING = ("model", "train_share", "gap_share", "lowest_score", "report_score")


def read_plan(path):
    return yaml.safe_load(path.read_text())


def train(cfg, plan, args):
    samples, held = mixed_samples(plan["sets"].values())
    settings = {**{k: v for k, v in cfg["train"].items() if k not in ONLY_SCORING},
                **plan["train"]}
    if args.steps:
        settings["steps"] = args.steps
    print(f"{len(samples)} pictures to train on, {len(held)} held out")
    done = train_detector(samples[:args.pictures] + samples[len(samples) - args.pictures:]
                          if args.pictures else samples, plan["classes"], settings,
                          Path(cfg["paths"]["outputs"]) / "models" / args.name,
                          stop_after=args.stop_after)
    print("stopped early, as asked" if done is None else
          json.dumps({k: v for k, v in done.items() if k not in ("settings", "key")}, indent=1))


def held_out(cfg, plan, args):
    """People in clips of the training set that were kept apart."""
    _, held = mixed_samples(plan["sets"].values())
    pattern = next(s["clip"] for s in plan["sets"].values() if "clip" in s)
    settings = {**cfg["train"], "weights": str(Path(cfg["paths"]["outputs"]) / "models" / args.name),
                "revision": None, "score": cfg["train"]["report_score"]}
    settings.pop("side")
    detector, pairs = RfDetrDetector(settings), defaultdict(list)
    try:
        for s in held[::args.every]:
            truth = [{"class_name": o["name"], "box": o["box"], "track_id": None, "score": None}
                     for o in s["objects"]]
            image = cv2.imread(str(s["path"]))
            if image is None:
                raise ValueError(f"cannot read {s['path']}")
            pairs[clip_of(s, pattern)].append(
                (truth, _found(detector, image, s["labelled"], cfg["detect"])))
    finally:
        detector.close()
    for clip, frames in pairs.items():
        for name, r in score(frames, cfg["eval"]["iou"]).items():
            print(f"{clip}: {len(frames)} pictures, {name}: {r['tp']} right, {r['fp']} wrong, "
                  f"of {r['truth']}")


def label(cfg, args, weights):
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["work"] = str(args.work)
    cfg["detect"]["specialist"]["weights"] = weights
    pipe = Pipeline(cfg)
    version = register_classes(pipe.store, args.recording, args.class_list)
    run = pipe.detect(args.recording, version)
    rows = pipe.store.annotations(pipe.track(args.recording, run["run_id"])["run_id"])
    classes = [c["name"] for c in yaml.safe_load(args.class_list.read_text())["classes"]]
    return score_arm(pipe.store, {args.recording: rows}, classes, cfg["eval"]["iou"])["before"]


def judge(cfg, plan, args):
    before = label(cfg, args, cfg["detect"]["specialist"]["weights"])
    after = label(cfg, args, f"models/{args.name}") if args.name != "none" else None
    for title, report in (("in use", before), ("new", after)):
        for name, r in (report or {}).items():
            print(f"{title:<7}{name:<12}{r['tp']:>6} right{r['fp']:>6} wrong of {r['truth']:<6}"
                  + (f"AP50 {r['ap50']:.3f}" if r.get("ap50") is not None else ""))
    if after:
        print(json.dumps(verdict(plan["rule"], before, after), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["train", "held-out", "judge"])
    parser.add_argument("name", help="folder of the model, below outputs/models")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--steps", type=int, help="another number of steps than in the plan")
    parser.add_argument("--stop-after", type=int, help="end early, as an interruption would")
    parser.add_argument("--pictures", type=int, help="only so many of each end of the list")
    parser.add_argument("--every", type=int, default=1, help="held-out: only every n-th picture")
    parser.add_argument("--recording", help="judge: the clip, in the store below --work")
    parser.add_argument("--work", type=Path, default=Path("outputs/bench/visdrone-top"))
    parser.add_argument("--class-list", type=Path,
                        default=Path("outputs/bench/visdrone-top/classes_7.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    {"train": train, "held-out": held_out, "judge": judge}[args.what](
        load_config(None), read_plan(args.plan), args)


if __name__ == "__main__":
    main()
