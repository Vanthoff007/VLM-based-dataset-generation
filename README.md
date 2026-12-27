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

## Architecture

```mermaid
---
config:
  theme: base
  themeVariables:
    fontSize: 15px
    lineColor: "#64748b"
  flowchart:
    wrappingWidth: 700
    nodeSpacing: 35
    rankSpacing: 35
---
flowchart TB
  subgraph all["Every stage reads from and adds to one record store (Parquet and DuckDB). Nothing is overwritten."]
    direction TB
    subgraph label["Label the video"]
        direction LR
        video(["<b>Video</b><br/>phone, drone,<br/>robot or AirSim"])
        ingest["<b>1. Ingest</b><br/>frames, timestamps<br/><i>PyAV</i>"]
        propose["<b>2. Propose classes</b><br/>list you can edit<br/><i>Qwen3.5-4B</i>"]
        detect["<b>3. Detect</b><br/>boxes per frame<br/><i>LLMDet base</i>"]
        video --> ingest --> propose --> detect
    end

    subgraph build["Build the dataset"]
        direction LR
        track["<b>4. Track</b><br/>one ID per object<br/><i>BoT-SORT</i>"]
        check["<b>5. Check</b><br/>passed or doubtful<br/><i>size and overlap</i>"]
        export["<b>6. Export</b><br/>validated files<br/><i>COCO and YOLO</i>"]
        dataset(["<b>Dataset</b><br/>images, labels,<br/>provenance"])
        track --> check --> export --> dataset
    end

    subgraph fix["Correct doubtful labels"]
        direction LR
        out["<b>Review export</b><br/>doubtful labels<br/>and a sample"]
        cvat["<b>CVAT</b><br/>a person corrects<br/>the labels"]
        back["<b>Review import</b><br/>corrections become<br/>new records"]
        newset(["<b>New dataset<br/>version</b>"])
        out --> cvat --> back --> newset
    end

    label --> build --> fix
  end

  classDef io fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef step fill:#ffffff,stroke:#94a3b8,color:#0f172a
  classDef human fill:#fef3c7,stroke:#d97706,color:#0f172a
  classDef data fill:#f0fdf4,stroke:#16a34a,color:#0f172a
  classDef group fill:#f1f5f9,stroke:#cbd5e1,color:#0f172a
  class video,dataset,newset io
  class ingest,propose,detect,track,check,export,out,back step
  class cvat human
  class all data
  class label,build,fix group
```

The second detector and the masks are written but not in the diagram, because they have only been
tested with made-up models.

| Stage | What it does | Code in `src/perceptra/` |
|---|---|---|
| Ingest | Reads real frame timestamps (also at a variable frame rate), rotation, resolution and a file hash. Takes 10 frames per second. | `ingest.py`, `airsim.py` |
| Propose | A vision-language model suggests classes and writes them to a YAML file. `run` goes on without waiting for your approval and shows a warning. | `classes.py`, `models/qwen.py` |
| Detect | Finds the classes from that file: on the full frame at eye level, and on overlapping tiles plus the full frame for views from above | `detect.py`, `tiling.py`, `models/llmdet.py` |
| Track | Gives each object one identity within its class and corrects for camera motion | `track.py` |
| Check | Marks each label as passed or doubtful, without changing it. The default checks compare sizes with the cars (top-down only) and look for boxes inside boxes (views from above). | `quality.py` |
| Export | Writes COCO, YOLO, a provenance file and a preview video, then validates the files. Contains all labels by default. | `export.py`, `preview.py` |
| Review | Writes labels for CVAT and reads the corrections back. Tested with files only, not yet in CVAT itself. | `review.py`, `labels.py` |
| Score | Compares labels with ground truth from AirSim or drawn by hand | `evaluate.py` |
| Upload | Sends a dataset to a private Hugging Face repository, only when you ask for it | `hub.py` |
| Second detector and masks | Compares the labels with a second detector and stores outlines. Not used by exports. **Tested only with made-up models.** | `second.py`, `models/owlv2.py`, `models/sam2.py` |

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
| Second detector (never run) | [OWLv2 base](https://huggingface.co/google/owlv2-base-patch16-ensemble), or [MM Grounding DINO tiny](https://huggingface.co/openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det) | pinned revision | Apache-2.0 |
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

### Second detector and masks (not tried on a GPU yet)

These two are written and tested only with made-up models. Each downloads its own weights the
first time. Their results are stored, but exports do not use them yet.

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
it. Close it, or set `propose: {image_side: 448}` in your own file.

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
