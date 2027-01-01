"""Judge a detector trained on street pictures by the rule in configs/eye_level.yaml.

    python tools/people_trial.py train eye-trial --plan configs/eye_level.yaml
    python tools/eye_level_trial.py limit eye-trial    # score limit, from held-out pictures
    python tools/benchmark.py udacity --detectors common --no-class-check \\
        --config outputs/models/eye-trial/settings.yaml --json outputs/eye_trial.json
    python tools/eye_level_trial.py judge --now llmdet.json --public public.json --new new.json

`limit` also writes the settings file that makes the pipeline use the new detector.
"""

import argparse
import json
import logging
from pathlib import Path

import cv2
import yaml

from perceptra.config import load_config
from perceptra.evaluate import score
from perceptra.mixed import mixed_samples, replaces
from perceptra.models.rfdetr import RfDetrDetector
from perceptra.trial import _found

PLAN = Path("configs/eye_level.yaml")


def found_in(held, weights, cfg, side):
    """Truth and detections per held-out picture, for the classes checked in it."""
    settings = {**cfg["detect"]["common"], "weights": str(weights), "revision": None,
                "side": side}
    detector, pairs = RfDetrDetector(settings), []
    try:
        for s in held:
            image = cv2.imread(str(s["path"]))
            if image is None:
                raise ValueError(f"cannot read {s['path']}")
            truth = [{"class_name": o["name"], "box": o["box"], "track_id": None, "score": None}
                     for o in s["objects"]]
            pairs.append((truth, _found(detector, image, s["labelled"], cfg["detect"])))
    finally:
        detector.close()
    return pairs


def f1(report):
    return 2 * report["tp"] / (2 * report["tp"] + report["fp"] + report["fn"])


def limit(cfg, plan, args):
    weights = Path(cfg["paths"]["outputs"]) / "models" / args.name
    _, held = mixed_samples(plan["sets"].values())
    pairs, best = found_in(held, weights, cfg, plan["train"]["side"]), {}
    for at in plan["limits"]:
        sure = [(truth, [d for d in found if d["score"] >= at]) for truth, found in pairs]
        report = score(sure, cfg["eval"]["iou"])
        total = {k: sum(r[k] for n, r in report.items() if n != "all") for k in ("tp", "fp", "fn")}
        best[at] = f1(total)
        print(f"limit {at}: F1 {best[at]:.3f}", total)
    chosen = max(best, key=best.get)
    settings = {"detect": {"common": {
        "views": ["eye-level"], "weights": str(weights), "revision": None,
        "side": plan["train"]["side"], "classes": plan["classes"], "not_alone": [],
        "track": {"high": chosen, "new_track": chosen}}}}
    (weights / "settings.yaml").write_text(yaml.safe_dump(settings))
    print(f"chosen: {chosen}, {len(held)} pictures")


def last_scores(path):
    (versions,) = json.loads(path.read_text())[0]["scores"].values()
    return versions["before"]


def judge(cfg, plan, args):
    reports = {k: last_scores(getattr(args, k)) for k in ("now", "public", "new")}
    for title, report in reports.items():
        for name, r in report.items():
            print(f"{title:<8}{name:<8}{r['tp']:>6} right{r['fp']:>6} wrong of {r['truth']:<6}"
                  + (f"AP50 {r['ap50']:.3f}" if r.get("ap50") is not None else ""))
    print(json.dumps(replaces(plan["rule"], **reports), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["limit", "judge"])
    parser.add_argument("name", nargs="?", help="limit: folder of the model, below outputs/models")
    parser.add_argument("--plan", type=Path, default=PLAN)
    for which in ("now", "public", "new"):
        parser.add_argument(f"--{which}", type=Path, help="judge: a file from tools/benchmark.py")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    {"limit": limit, "judge": judge}[args.what](load_config(None),
                                                yaml.safe_load(args.plan.read_text()), args)


if __name__ == "__main__":
    main()
