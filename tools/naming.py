"""How much would better names gain? Scores stored vehicle boxes with and without their names.

    python tools/naming.py --json outputs/naming.json
    python tools/naming.py --plan my_plan.yaml --sets auair

Only reads what is stored: no model runs, and no GPU is needed. configs/naming.yaml names the runs.
"""

import argparse
import json
from pathlib import Path

from perceptra.config import load_config
from perceptra.naming import BOX_OUTCOMES, OBJECT_OUTCOMES, load_frames, read_plan, report
from perceptra.store import Store

GROUPS = {"vehicles": ("car", "van", "truck", "bus"),
          "with_bikes": ("car", "van", "truck", "bus", "motorcycle", "bicycle")}
VAN_AS_CAR = {"van": "car"}
MIN_SIDE = 32  # pixels; below this a classifier sees too little


def score_set(chosen, threshold, min_side):
    store = Path(chosen["store"])
    if not store.is_dir():
        raise FileNotFoundError(f"no store at {store}")
    leave_out = frozenset(json.loads(Path(chosen["leave_out"]).read_text())
                          if chosen.get("leave_out") else ())
    result = {"note": chosen.get("note")}
    ways = {"as_labelled": chosen.get("same") or {}}
    ways["van_as_car"] = ways["as_labelled"] | VAN_AS_CAR
    for way, same in ways.items():
        frames = load_frames(Store(store), {**chosen, "same": same}, leave_out)
        result[way] = {"frames": len(frames), **{
            name: report(frames, group, threshold, min_side) for name, group in GROUPS.items()}}
    return result


def cell(value):
    return "–" if value is None else f"{value:.2f}"


def show(title, r):
    print(f"\n{title}")
    for key in ("before", "merged", "merged_single"):
        s = r[key]
        print(f"  {key:<14} P {cell(s['precision'])} R {cell(s['recall'])} F1 {cell(s['f1'])}"
              f"  {s['tp']}/{s['fp']} of {s['truth']}")
    for name, c in r["objects"].items():
        if c["truth"] or r["boxes"][name][BOX_OUTCOMES[3]]:
            b = r["before_by_class"].get(name, r["before"])
            print(f"  {name:<11}{c['truth']:>6}", *(f"{k} {c[k]}" for k in OBJECT_OUTCOMES),
                  "| before", f"{b['tp']}/{b['fp']}",
                  "| boxes", *(f"{k} {r['boxes'][name][k]}" for k in BOX_OUTCOMES),
                  "| named", r["confusion"].get(name, ""))
    for key in ("average", "best"):
        print(f"  {key}:", {k: round(v, 3) for k, v in (r[key] or {}).items() if v is not None})
    for key in ("pairs", "size", "voting", "missed_with_outside_name", "boxes_on_other_objects"):
        print(f"  {key}: {r[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, default=Path("configs/naming.yaml"))
    parser.add_argument("--sets", nargs="+", help="only these sets of the plan")
    parser.add_argument("--min-side", type=int, default=MIN_SIDE,
                        help="longer side in pixels from which a classifier could judge a box")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    plan, threshold = read_plan(args.plan), load_config(None)["eval"]["iou"]
    unknown = set(args.sets or ()) - set(plan)
    if unknown:
        parser.error(f"not in the plan: {sorted(unknown)}")
    results = {}
    for name in args.sets or plan:
        results[name] = score_set(plan[name], threshold, args.min_side)
        for way in ("as_labelled", "van_as_car"):
            for group in GROUPS:
                show(f"{name}, {way}, {group}", results[name][way][group])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
