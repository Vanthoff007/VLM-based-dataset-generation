# Features

What exists in Perceptra, and how each part was checked. Accuracy numbers are in
[docs/results.md](docs/results.md), open problems in [ISSUES.md](ISSUES.md) and unfinished work in
[WIP.md](WIP.md).

"Real run" means it ran with the real models on five clips: three simulated (AirSim) and two real. Scores on
real footage come from public sets ([docs/benchmark.md](docs/benchmark.md)).
A real run shows that a feature works, not that its labels are right.

## Works today

| Feature | Command | Code in `src/perceptra/` | How it was checked |
|---|---|---|---|
| Read video with its real timestamps, rotation and a file hash | `run` | `ingest.py` | Unit tests, real run |
| Read AirSim recordings with exact boxes, in two folder layouts | `run` | `airsim.py` | Unit tests; real run with one layout |
| Find objects of the listed classes, with overlapping tiles for views from above | `run` | `detect.py`, `tiling.py`, `models/llmdet.py` | Unit tests, AirSim scores, samples by eye |
| Follow objects and correct for camera motion. Boxes that join no track and tracks under 3 boxes are left out of the labels, but stay in the store | `run` | `track.py` | Unit tests; identity switches counted on AirSim, left-out boxes on AirSim and real clips ([docs/results.md](docs/results.md#what-the-tracker-leaves-out)) |
| Mark labels as passed or doubtful by fixed rules | `run`, `check` | `quality.py` | Unit tests, AirSim scores, samples by eye |
| Write COCO, YOLO, provenance and a preview video, then validate | `run`, `export`, `validate` | `export.py`, `preview.py` | Unit tests, real run |
| Trace a label to its frame, time and model runs | `trace` | `export.py` | Unit tests |
| Use the stored tracks that fit the settings in force, never just the newest, or the run you name | option `--run` of `eval`, `export`, `check` and others | `pipeline.py`, `cli.py` | Unit tests; every stored AirSim run scored by number |
| Score labels per class and view | `eval` | `evaluate.py` | Unit tests, used on the AirSim clips |
| Score the detectors and the class check on three public sets of real footage, which you download yourself | `python tools/benchmark.py` | `benchmark.py`, `tools/benchmark.py` | Unit tests; used for [docs/benchmark.md](docs/benchmark.md) |
| Ask Qwen what each tracked object is, and mark disagreements and duplicates as doubtful. Only on request; `class_check.in_run` is off | `check-classes` | `classcheck.py`, `duplicates.py` | Unit tests; real run and scores on the three AirSim clips ([docs/quality.md](docs/quality.md#asking-a-model-what-each-object-is)) |
| Score the class check against exact labels | `score-checks` | `scorecheck.py` | Unit tests, used on the AirSim clips |
| Leave out near-identical frames when exporting. Off | setting `export.thin` | `thin.py` | Unit tests; frames counted on the AirSim clips. A detector trained on the remaining frames was a little worse |
| Let your own trained detector take over the classes it knows in chosen views. On for top-down clips once its weights are there; without them LLMDet does it all. Another general model can find the remaining classes (`beside`, off) | `run`, setting `detect.specialist` | `specialist.py`, `pipeline.py` | Unit tests; real run and scores on the top-down AirSim clip ([docs/detectors.md](docs/detectors.md#in-the-normal-pipeline)) |
| A small public detector (RF-DETR Large) for the common road classes in angled clips. It does not know vans, and `run` says so | `run`, setting `detect.common` | `specialist.py`, `pipeline.py`, `models/rfdetr.py` | Unit tests; scored on AirSim and real footage: about ten times faster than LLMDet and no worse overall ([docs/detectors.md](docs/detectors.md#rf-detr-large-with-public-weights-for-angled-clips)) |
| Different detector and tracker settings for each view | settings `detect.by_view`, `track.by_view` | `config.py` | Unit tests; not used by default. An example is in [docs/detectors.md](docs/detectors.md) |
| Pick frames for labelling by hand | `pick-frames` | `cli.py` | Unit tests; no frames have been labelled yet |
| Send a dataset to a private Hugging Face repository | `upload` | `hub.py` | Unit tests |
| Write labels for CVAT and read corrections back | `review-export`, `review-import` | `review.py`, `labels.py` | Unit tests and a file changed by a script; never opened in CVAT |
| Reuse finished stages and never overwrite records | all | `runs.py`, `store.py` | Unit tests, real run |

## New or not fully tested

The last column says what is known about each. Unless it names a score, nothing is known about how well
the feature works.

| Feature | Command | Code | State |
|---|---|---|---|
| Class proposals from full frames and zoomed-in tiles | `run`, `propose` | `propose.py`, `asking.py` | **Used at eye level.** Scored on AirSim: better there, worse top-down ([docs/results.md](docs/results.md#longer-class-lists)) |
| Class proposals from one question about four full frames | `run`, `propose` | `propose.py` | **Used for all other views.** Gives the same lists as the ones scored on AirSim |
| Starter list of usual classes: confirmed by the model, added whole, or used as the only classes allowed | settings `propose.scene`, `propose.starter` | `propose.py` | Off. Scored on AirSim |
| Protection of class files a person has edited or approved | `run --propose-again` | `classes.py` | On |
| Exporting the suggested class in place of the label | setting `class_check.apply` | `classcheck.py`, `export.py` | Off. The suggestions were scored: they help from straight above, not in the other views |
| Training a small detector (RF-DETR) on our labels or on exact ones, scored on held-out frames | `train` | `train.py`, `trial.py`, `samples.py`, `models/rfdetr.py` | Unit tests; run on the AirSim clips, one street only ([docs/training.md](docs/training.md)) |
| Training a small detector on pictures with a COCO file, to use in the pipeline | `train-files` | `train.py`, `samples.py`, `models/rfdetr.py` | Unit tests; trained on real drone photos. Better than LLMDet top-down, worse in the other views ([docs/detectors.md](docs/detectors.md)) |
| Training on several sets that label different classes: a class nobody labelled in a picture is left out of the loss there | `tools/people_trial.py` | `mixed.py` | Unit tests; used for two trials, neither good enough to use ([docs/training.md](docs/training.md#people-from-above-a-trial-on-two-sets)) |
| Choosing and fetching street pictures from Open Images, with the source and licence of each | `tools/open_images.py`, `tools/eye_level_trial.py` | `openimages.py` | Unit tests; 8,000 pictures fetched for the eye-level trial ([docs/training.md](docs/training.md#eye-level-a-trial-on-street-pictures)) |
| Open an exported dataset in FiftyOne, as an optional extra | `fiftyone` | `fiftyone_export.py` | Unit tests; tried with the real FiftyOne 1.22 on one dataset of 250 pictures, but not looked at in its app ([docs/usage.md](docs/usage.md#looking-through-a-dataset-in-fiftyone)) |
| Counting wrong names and missed objects in stored runs | `tools/naming.py` | `naming.py` | Unit tests; run on nine sets ([docs/naming.md](docs/naming.md)). The code that read two of them, KITTI and VisDrone at an angle, is deleted |
| Second detector | `cross-check` | `second.py`, `models/owlv2.py` | Only on request; not used by exports. OWLv2 itself was scored on AirSim as the main detector, and on real footage: no clear win in any view ([docs/detectors.md](docs/detectors.md)) |
| Masks | `mask` | `second.py`, `models/sam2.py` | Only on request; not exported |

On 2 January 2027 all 433 tests passed, without a GPU.
