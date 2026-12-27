# Features

What exists in Perceptra, and how each part was checked. Accuracy numbers are in
[docs/results.md](docs/results.md), open problems in [ISSUES.md](ISSUES.md) and unfinished work in
[WIP.md](WIP.md).

"Real run" means it ran with the real models on five clips: three simulated (AirSim) and two real.
A real run shows that a feature works, not that its labels are right.

## Works today

| Feature | Command | Code in `src/perceptra/` | How it was checked |
|---|---|---|---|
| Read video with its real timestamps, rotation and a file hash | `run` | `ingest.py` | Unit tests, real run |
| Read AirSim recordings with exact boxes, in two folder layouts | `run` | `airsim.py` | Unit tests; real run with one layout |
| Find objects of the listed classes, with overlapping tiles for views from above | `run` | `detect.py`, `tiling.py`, `models/llmdet.py` | Unit tests, AirSim scores, samples by eye |
| Follow objects and correct for camera motion | `run` | `track.py` | Unit tests, identity switches counted on AirSim |
| Mark labels as passed or doubtful by fixed rules | `run`, `check` | `quality.py` | Unit tests, AirSim scores, samples by eye |
| Write COCO, YOLO, provenance and a preview video, then validate | `run`, `export`, `validate` | `export.py`, `preview.py` | Unit tests, real run |
| Trace a label to its frame, time and model runs | `trace` | `export.py` | Unit tests |
| Score labels per class and view | `eval` | `evaluate.py` | Unit tests, used on the AirSim clips |
| Pick frames for labelling by hand | `pick-frames` | `cli.py` | Unit tests; no frames have been labelled yet |
| Send a dataset to a private Hugging Face repository | `upload` | `hub.py` | Unit tests |
| Write labels for CVAT and read corrections back | `review-export`, `review-import` | `review.py`, `labels.py` | Unit tests and a file changed by a script; never opened in CVAT |
| Reuse finished stages and never overwrite records | all | `runs.py`, `store.py` | Unit tests, real run |

## Written, never run with real models

These have only been tested with made-up models. Nothing is known about how well they work.

| Feature | Command | Code | State |
|---|---|---|---|
| Class proposals from full frames and zoomed-in tiles, with synonyms merged and the support of each class counted | `run`, `propose` | `propose.py`, `asking.py` | **Used for every new clip.** It replaced the old proposer, which had real runs |
| Starter list of usual classes, confirmed by the model or added whole | setting `propose.scene` | `propose.py` | Off |
| Protection of class files a person has edited or approved | `run --propose-again` | `classes.py` | On |
| Asking Qwen what each tracked object is | `check-classes` | `classcheck.py` | Only on request; `class_check.in_run` is off |
| Finding one object tracked as two classes | `check-classes` | `duplicates.py` | Part of the check above |
| Exporting the suggested class in place of the label | setting `class_check.apply` | `classcheck.py`, `export.py` | Off |
| Second detector | `cross-check` | `second.py`, `models/owlv2.py` | Only on request; not used by exports |
| Masks | `mask` | `second.py`, `models/sam2.py` | Only on request; not exported |

On 27 December 2026 all 240 tests passed, without a GPU.
