# Perceptra

Perceptra turns ordinary video, filmed from any angle by a phone, a drone or a robot's camera, into
a COCO and YOLO dataset. It is for people who train object detectors for robots and drones and do
not want to draw every box by hand. Models that run on your own GPU propose the classes, find the
objects and follow them through the clip. Every exported label can be traced back to its frame, its
original timestamp and the exact model runs that made it.

**This is an early version, and its labels need checking before you train on them.** Accuracy has
only been measured on simulated video, where cars scored best and several classes were often wrong
or missed. On the real drone clip, most bus and truck labels looked wrong. The numbers are in
[docs/results.md](docs/results.md).

[FEATURES.md](FEATURES.md) lists what works and how it was checked, [ISSUES.md](ISSUES.md) the open
problems, and [WIP.md](WIP.md) the unfinished work.

## Architecture

![A video goes through class proposal, object detection, tracking and quality checks, a person corrects doubtful labels in CVAT, and the result is a COCO and YOLO dataset.](docs/architecture.svg)

The class check is not in the diagram because it only runs when you ask for it. The second detector
and the masks are not in it because they have only been tested with made-up models.

| Stage | What it does | Code in `src/perceptra/` |
|---|---|---|
| Ingest | Reads real frame timestamps (also at a variable frame rate), rotation, resolution and a file hash. Takes 10 frames per second. | `ingest.py`, `airsim.py` |
| Propose | A vision-language model suggests classes and writes them to a YAML file. At eye level it looks at full frames and zoomed-in tiles; in the other views it looks at four full frames, because longer lists did not help there. `run` goes on without waiting for your approval and shows a warning. For road footage, a [starter list](docs/results.md#longer-class-lists) keeps unrelated classes out. **For views from above, check the list and keep it short: long lists gave worse labels.** | `propose.py`, `asking.py`, `classes.py`, `models/qwen.py` |
| Detect | Finds the classes from that file: on the full frame at eye level, and on overlapping tiles plus the full frame for views from above | `detect.py`, `tiling.py`, `models/llmdet.py` |
| Track | Gives each object one identity within its class and corrects for camera motion | `track.py` |
| Check | Marks each label as passed or doubtful, without changing it. The default checks compare sizes with the cars (top-down only) and look for boxes inside boxes (views from above). | `quality.py` |
| Export | Writes COCO, YOLO, a provenance file and a preview video, then validates the files. Contains all labels by default. | `export.py`, `preview.py` |
| Review | Writes labels for CVAT and reads the corrections back. Tested with files only, not yet in CVAT itself. | `review.py`, `labels.py` |
| Score | Compares labels with ground truth from AirSim or drawn by hand | `evaluate.py` |
| Upload | Sends a dataset to a private Hugging Face repository, only when you ask for it | `hub.py` |
| Class check | Asks the vision-language model what each tracked object is and marks disagreements as doubtful. Runs only with `check-classes`. On simulated clips it doubted 43 of 56 wrong tracks and 3 of 72 right ones. | `classcheck.py`, `duplicates.py`, `scorecheck.py` |
| Second detector and masks | Compares the labels with a second detector and stores outlines. Not used by exports. OWLv2 was [compared with the main detector](docs/detectors.md) on simulated video; the masks were tested only with made-up models. | `second.py`, `models/owlv2.py`, `models/sam2.py` |

`pipeline.py` runs the stages in order and `cli.py` holds the commands. Stages exchange data only
through the store (`store.py`), and nothing in it is ever overwritten. A stage that has already run
with the same input, model and settings is not run again (`runs.py`). Only one large model is on the
GPU at a time. [Known limits](#known-limits) lists what is not supported yet.

## Tech stack

Python 3.12 or later, on Linux with an NVIDIA GPU. The versions are those in [uv.lock](uv.lock). The
exact model revisions are in [src/perceptra/default.yaml](src/perceptra/default.yaml).

| Job | Tool or model | Version | Licence |
|---|---|---|---|
| Class proposals | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) in 4-bit | pinned revision | Apache-2.0 |
| Detection | [LLMDet base](https://huggingface.co/iSEE-Laboratory/llmdet_base) | pinned revision | Apache-2.0 |
| Second detector (OWLv2 scored on simulated video, the other never run) | [OWLv2 base](https://huggingface.co/google/owlv2-base-patch16-ensemble), or [MM Grounding DINO tiny](https://huggingface.co/openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det) | pinned revision | Apache-2.0 |
| Masks (never run) | [SAM 2.1 small](https://huggingface.co/facebook/sam2.1-hiera-small) | pinned revision | Apache-2.0 |
| Running the models | PyTorch, torchvision | 2.16.0, 0.29.2 | BSD-3-Clause and other permissive licences |
| | Transformers, Accelerate | 5.27.1, 1.16.0 | Apache-2.0 |
| | bitsandbytes (4-bit) | 0.51.0 | MIT |
| Tracking | trackers (BoT-SORT) | 2.7.1 | Apache-2.0 |
| | supervision | 0.34.2 | MIT |
| Reading and writing video | PyAV | 19.1.0 | BSD-3-Clause |
| Images | OpenCV | 5.1.0.95 | Apache-2.0 |
| | Pillow | 13.0.0 | MIT-CMU |
| Numbers | NumPy | 2.5.5 | BSD-3-Clause and other permissive licences |
| Record store | PyArrow (Parquet) | 27.0.0 | Apache-2.0 |
| | DuckDB | 2.0.1 | MIT |
| Settings and class lists | PyYAML | 6.0.5 | MIT |
| Upload | huggingface_hub | 2.8.0 | Apache-2.0 |
| Tests and lint | pytest, pytest-cov, Ruff | 9.2.0, 7.1.0, 0.17.8 | MIT |

PyAV and OpenCV come with FFmpeg libraries, and PyTorch with NVIDIA libraries, under other
licences. [THIRD_PARTY_LICENCES.md](THIRD_PARTY_LICENCES.md) explains this.

## Install

You need Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The defaults were chosen for an
NVIDIA GPU with 4 GB of memory. The first run downloads about 10 GB of model weights.

```bash
uv sync
```

## Run

Put clips in `data/raw/` and give each one a view in `data/raw/clips.yaml`:

```yaml
my_clip.mp4:
  view: high-angle   # eye-level, high-angle or top-down
```

Then process the whole folder:

```bash
uv run perceptra run data/raw
```

The two sample clips are not in git. [data/raw/SOURCES.md](data/raw/SOURCES.md) says where to get
them. You find the results here:

- `classes/`: one class list per clip. Edit it and run the same command again. Only the stages
  that depend on it are repeated. An optional `prompt` per class changes the words given to the
  detector without changing the class name.
- `outputs/previews/`: the clip with its labels drawn on.
- `outputs/datasets/<version>/`: `annotations/` (COCO), `images/`, `labels/` and `data.yaml`
  (YOLO), and `provenance.json`. The validation part is the end of the clip, because a random
  split would put nearly identical frames on both sides.

To check the classes before detection starts, run `propose` first:

```bash
uv run perceptra propose data/raw
```

To also send each finished dataset to a private Hugging Face repository, sign in once with
`uv run hf auth login` and add `--upload`:

```bash
uv run perceptra run data/raw --upload
```

`uv run perceptra upload <dataset version>` does the same for a dataset you already have. See
[docs/demo.md](docs/demo.md) for showing the results to other people and for what to check before
making a dataset public.

Other commands:

```bash
uv run perceptra list
```

```bash
uv run perceptra validate <dataset version>
```

```bash
uv run perceptra trace <dataset version> <COCO annotation id>
```

## Checking and correcting labels

`run` marks every label as passed or doubtful. To see the counts again:

```bash
uv run perceptra check <recording id>
```

A dataset normally contains all labels. This writes one with only those that passed, and records
the choice in the dataset:

```bash
uv run perceptra export <recording id> --labels passed
```

**A passed label is not a proven one.** [docs/quality.md](docs/quality.md) says what the checks
look at, how well they work, and which checks are off because they did not help.

To have the vision-language model look at each tracked object first, run this before the export. It
takes 2 to 3 minutes for a clip of 250 frames and marks more wrong labels as doubtful:

```bash
uv run perceptra check-classes <recording id>
```

Neighbouring video frames are often nearly the same. To leave such frames out of the dataset, put
`export: {thin: {use: true}}` in your own settings file.

To correct labels by hand in [CVAT](https://www.cvat.ai/), write the doubtful ones, a few random
passed ones and their frames to a folder. `HOW_TO.txt` in that folder explains the steps:

```bash
uv run perceptra review-export <recording id> --max-frames 20
```

Read the corrected file back. The old labels stay in the store, the corrections are added next to
them, and you get a new dataset version. This was tested with files only, not yet in CVAT itself:

```bash
uv run perceptra review-import <folder> <corrected file>
```

### Second detector and masks

These two commands are tested only with made-up models. Each downloads its own weights the first time.
Their results are stored, but exports do not use them yet. OWLv2 can also replace the main detector for
one view: [docs/detectors.md](docs/detectors.md) has its scores and the settings.

```bash
uv run perceptra cross-check <recording id>
```

```bash
uv run perceptra mask <recording id>
```

`cross-check` asks a second detector, OWLv2, whether it finds the same class at the same place.
MM Grounding DINO can be chosen instead, but it is closely related to LLMDet, so their agreement
is weak evidence. `mask` draws an outline for every label with SAM 2.1.

## Settings

All settings and their meaning are in [src/perceptra/default.yaml](src/perceptra/default.yaml).
Put only what you want to change in your own file:

```bash
uv run perceptra --config my_settings.yaml run data/raw
```

If the GPU runs out of memory while classes are proposed, another program is probably using some of
it. Close it, or show smaller pictures: `propose: {image_side: 448}` at eye level and
`propose: {together: {image_side: 384}}` in the other views. `class_check` has its own size,
`crop_side`.

The view decides the detection mode: full frame at eye level, tiles for high-angle and top-down
clips, where objects are small. To use a different model, write a class with the small interface
in `src/perceptra/models/__init__.py`, register it there and name it in the settings.

## Measuring quality

### Real video

Pick evenly spaced frames, draw the boxes by hand in any tool that writes COCO, and score:

```bash
uv run perceptra pick-frames <recording id> --count 20
```

```bash
uv run perceptra eval <recording id> --labels hand_labels/<recording id>/labels.json
```

Frames you have not marked as `reviewed` are not scored. Label frames without looking at the
model's output first, or the score will flatter the model.

### AirSim recordings

[docs/airsim_recording.md](docs/airsim_recording.md) describes what to record.
[docs/airsim_setup.md](docs/airsim_setup.md) has the settings, the commands and a helper that writes
the two extra files.

An AirSim recording folder goes through the same `run` command. It needs `airsim_rec.txt`,
`images/` with scene (type 0) and segmentation (type 5) images of the same size, and two files:

```
labels.json  {"background_rgb": [0,0,0], "objects": [{"id": 1, "rgb": [255,0,0], "name": "car_1", "class": "car"}]}
clip.json    {"shot": "phone" | "drone_high" | "drone_top", "source": "AirSim", "simulated": true}
```

A second layout works as well: a folder with numbered images in `rgb/` and `seg/`, `objects.json`
(name, class and colour of each object) and `camera.csv` (time and camera angle of each frame).
The view then comes from the camera angle.

The segmentation images give exact boxes, masks and identities. The models never see them.
Then:

```bash
uv run perceptra eval
```

This prints precision, recall, AP50 and identity switches per class and view. An object with fewer
visible pixels than `airsim.min_object_pixels` counts neither for nor against the models. The first run
creates `class_mapping.yaml`, which links proposed names to the names in `labels.json`. Check it
and run the command again. Classes that are not mapped are listed and not scored. Results from
AirSim are always marked as simulated. They say nothing certain about real video.

Perceptra does not start AirSim. Close it before a run, since a 4 GB GPU cannot hold both.

## Known limits

- From straight above, the default detector misses a third of the cars. A detector you train on real drone
  photos did much better in the simulator ([docs/detectors.md](docs/detectors.md)).
- Exported datasets contain boxes only. Masks can be stored but are not exported yet.
- Two boxes of different classes that overlap almost completely are reduced to the better one
  before anything is stored, so the checks never see the strongest disagreements.
- One camera per recording. ROS bags, depth and LiDAR are not supported yet.
- Tracks are not joined again after an object has been out of sight for more than a second.
- Class lists belong to one clip, so datasets from different clips are not merged.

## Development

```bash
uv run pytest
```

```bash
uv run ruff check
```
