<a id="readme-top"></a>

<div align="center">

[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Apache 2.0 License][license-shield]][license-url]

<h1>Perceptra</h1>

<p>
  <strong>From raw video to a labelled dataset for robot vision.</strong>
  <br />
  Models on your own GPU propose the classes, find the objects and follow them through the clip.
  <br />
  <br />
  <a href="docs/usage.md"><strong>Read the guide »</strong></a>
  <br />
  <br />
  <a href="#experiments">Experiments</a>
  &middot;
  <a href="#results">Results</a>
  &middot;
  <a href="https://github.com/Vanthoff007/VLM-based-dataset-generation/issues">Report a bug</a>
</p>

</div>

<details>
  <summary>Table of contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About the project</a>
      <ul>
        <li><a href="#summary">Summary</a></li>
        <li><a href="#the-idea-in-more-detail">The idea in more detail</a></li>
        <li><a href="#tech-stack">Tech stack</a></li>
      </ul>
    </li>
    <li><a href="#architecture">Architecture</a></li>
    <li><a href="#getting-started">Getting started</a></li>
    <li><a href="#experiments">Experiments</a></li>
    <li>
      <a href="#results">Results</a>
      <ul>
        <li><a href="#known-limits">Known limits</a></li>
      </ul>
    </li>
    <li><a href="#bottlenecks">Bottlenecks</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#documentation">Documentation</a></li>
    <li><a href="#licence">Licence</a></li>
  </ol>
</details>

## About the project

Can a robot's own video become training data **without drawing every box by hand**? Perceptra turns
ordinary video, filmed from any angle by a phone, a drone or a robot's camera, into a COCO and YOLO
dataset. It is for people who train object detectors for robots and drones, and it runs on a laptop
GPU with 4 GB of memory.

### Summary

**The idea.** A vision-language model looks at the clip and suggests what to label. An
open-vocabulary detector finds those classes, a tracker gives each object one identity, and checks
mark doubtful labels for a person to correct.

**The result.** The whole pipeline works, but its labels need checking before you train on them. On
simulated video, cars come out best and several classes are often wrong or missed.

| Default labels, simulated video | Eye level | High angle | Top-down |
|---|---|---|---|
| Labels that are right (precision) | 78% | 73% | 70% |
| Objects that are found (recall) | 53% | 68% | 41% |
| AP50 for cars | 0.69 | 0.97 | 0.96 |
| Mean AP50 over all seven road classes | 0.36 | 0.35 | 0.38 |

Scored on three AirSim clips of 250 frames each, all showing the same street. The top-down column needs a
small detector that you [train yourself](docs/training.md#training-on-real-drone-photos) in about an hour.
Without it, the four numbers are 48%, 31%, 0.65 and 0.22.

**What we learned**

- The class list decides a lot. A class that is not on it is never labelled, but a long list makes the
  labels from above worse.
- No detector wins in every view. One trained on real drone photos is far better from straight above and
  worse elsewhere. A public one makes angled clips ten times faster without more mistakes overall.
- Asking a vision-language model about each tracked object finds many of the wrong labels and doubts
  few of the right ones.
- A detector can learn from these labels, but it learns clearly more from exact ones.

**Status: early version.** Accuracy was measured on one simulated street and on
[three sets of real footage](#real-video), where many labels are still wrong.

### The idea in more detail

Robots record far more video than anyone can label. Foundation models can name and find objects they
were never trained on, but each of them makes mistakes, so Perceptra is built around three rules:

- **Every label can be traced.** It leads back to its frame, its original timestamp and the exact
  model runs that made it. Nothing in the record store is ever overwritten.
- **Doubtful labels are marked, not hidden.** A person can correct them, or you can export only the
  labels that pass.
- **Models can be swapped.** Each one sits behind a small interface and is chosen in the settings, for
  one camera view if needed.

### Tech stack

[![Python][python-shield]][python-url]
[![PyTorch][pytorch-shield]][pytorch-url]
[![Hugging Face][hf-shield]][hf-url]
[![OpenCV][opencv-shield]][opencv-url]
[![NumPy][numpy-shield]][numpy-url]
[![DuckDB][duckdb-shield]][duckdb-url]
[![uv][uv-shield]][uv-url]

Python 3.12 or later, on Linux with an NVIDIA GPU. The main models are Qwen3.5-4B for class proposals,
LLMDet and RF-DETR for detection, and BoT-SORT for tracking.

<details>
<summary>All models and libraries, with versions and licences</summary>

<br />

The versions are those in [uv.lock](uv.lock). The exact model revisions are in
[src/perceptra/default.yaml](src/perceptra/default.yaml).

| Job | Tool or model | Version | Licence |
|---|---|---|---|
| Class proposals | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) in 4-bit | pinned revision | Apache-2.0 |
| Detection | [LLMDet base](https://huggingface.co/iSEE-Laboratory/llmdet_base) | pinned revision | Apache-2.0 |
| Detection in angled clips | [RF-DETR Large](https://huggingface.co/Roboflow/rf-detr-large), 136 MB | pinned revision | Apache-2.0 |
| Second detector (OWLv2 scored on simulated and real video, the other never run) | [OWLv2 base](https://huggingface.co/google/owlv2-base-patch16-ensemble), or [MM Grounding DINO tiny](https://huggingface.co/openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det) | pinned revision | Apache-2.0 |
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

PyAV and OpenCV come with FFmpeg libraries, and PyTorch with NVIDIA libraries, under other licences.
[THIRD_PARTY_LICENCES.md](THIRD_PARTY_LICENCES.md) explains this.

</details>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Architecture

![A video goes through class proposal, object detection, tracking and quality checks, a person corrects doubtful labels in CVAT, and the result is a COCO and YOLO dataset.](docs/architecture.svg)

1. **Propose.** Qwen3.5-4B looks at the clip and writes a class list that you can edit.
2. **Detect.** LLMDet finds those classes: on the full frame at eye level, and on overlapping tiles plus
   the full frame for views from above, where objects are small. In angled clips, the small RF-DETR Large
   finds the common road classes. In top-down clips, a detector trained on real drone photos finds the cars,
   trucks, buses and motorcycles, if you have trained it.
3. **Track.** BoT-SORT gives each object one identity and corrects for camera motion. Boxes that join no
   track, and tracks with fewer than 3 boxes, are left out.
4. **Check.** Fixed rules mark each label as passed or doubtful, without changing it.
5. **Review.** A person can correct the doubtful labels in CVAT. This was tested with files only, not
   yet in CVAT itself.
6. **Export.** The result is a COCO and YOLO dataset with a provenance file and a preview video.

Not in the diagram: the class check, which runs only when you ask for it, and the `cross-check` and `mask`
commands, which have only been tested with made-up models.

<details>
<summary>Every stage, with its code</summary>

<br />

| Stage | What it does | Code in `src/perceptra/` |
|---|---|---|
| Ingest | Reads real frame timestamps (also at a variable frame rate), rotation, resolution and a file hash. Takes 10 frames per second. | `ingest.py`, `airsim.py` |
| Propose | A vision-language model suggests classes and writes them to a YAML file. At eye level it looks at full frames and zoomed-in tiles; in the other views it looks at four full frames, because longer lists did not help there. `run` goes on without waiting for your approval and shows a warning. For road footage, a [starter list](docs/results.md#longer-class-lists) keeps unrelated classes out. **For views from above, check the list and keep it short: long lists gave worse labels.** | `propose.py`, `asking.py`, `classes.py`, `models/qwen.py` |
| Detect | Finds the classes from that file: on the full frame at eye level, and on overlapping tiles plus the full frame for views from above. In angled clips [RF-DETR Large](docs/detectors.md#rf-detr-large-with-public-weights-for-angled-clips) and in top-down clips [your own trained detector](docs/detectors.md#in-the-normal-pipeline) take over the classes they know. | `detect.py`, `tiling.py`, `specialist.py`, `models/llmdet.py`, `models/rfdetr.py` |
| Track | Gives each object one identity within its class and corrects for camera motion. [Leaves out](docs/results.md#what-the-tracker-leaves-out) boxes without a track and tracks under 3 boxes | `track.py` |
| Check | Marks each label as passed or doubtful, without changing it. The default checks compare sizes with the cars (top-down only) and look for boxes inside boxes (views from above). | `quality.py` |
| Export | Writes COCO, YOLO, a provenance file and a preview video, then validates the files. Contains all labels by default. | `export.py`, `preview.py` |
| Review | Writes labels for CVAT and reads the corrections back. Tested with files only, not yet in CVAT itself. | `review.py`, `labels.py` |
| Score | Compares labels with ground truth from AirSim or drawn by hand | `evaluate.py` |
| Upload | Sends a dataset to a private Hugging Face repository, only when you ask for it | `hub.py` |
| Class check | Asks the vision-language model what each tracked object is and marks disagreements as doubtful. Runs only with `check-classes`. On simulated clips it doubted 43 of 56 wrong tracks and 3 of 72 right ones. | `classcheck.py`, `duplicates.py`, `scorecheck.py` |
| Training | Trains a small detector on the labels, on exact ones or on pictures with a COCO file. Several sets that label different classes can be mixed. Runs only with `train`, `train-files` and the trial tools. | `train.py`, `trial.py`, `samples.py`, `mixed.py`, `openimages.py`, `models/rfdetr.py` |
| Second detector and masks | Compares the labels with a second detector and stores outlines. Not used by exports. OWLv2 was [compared with the main detector](docs/detectors.md) on simulated and real video; the masks were tested only with made-up models. | `second.py`, `models/owlv2.py`, `models/sam2.py` |

`pipeline.py` runs the stages in order and `cli.py` holds the commands. Stages exchange data only
through the store (`store.py`). A stage that has already run with the same input, model and settings is
not run again (`runs.py`). Only one large model is on the GPU at a time.

</details>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

You need Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with at least 4 GB of
memory. The first run downloads about 10 GB of model weights.

1. Clone the repository and install it:

   ```bash
   git clone https://github.com/Vanthoff007/VLM-based-dataset-generation.git
   cd VLM-based-dataset-generation
   uv sync
   ```

2. Put a clip in `data/raw/` and give it a view in `data/raw/clips.yaml`:

   ```yaml
   my_clip.mp4:
     view: high-angle   # eye-level, high-angle or top-down
   ```

3. Propose the classes, then check the list in `classes/`. For views from above, keep it short:

   ```bash
   uv run perceptra propose data/raw
   ```

4. Make the dataset:

   ```bash
   uv run perceptra run data/raw
   ```

The dataset is in `outputs/datasets/` and a video with the labels drawn on in `outputs/previews/`.
[docs/usage.md](docs/usage.md) covers everything else: correcting labels, settings, uploading and
measuring quality.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Experiments

Unless a row says otherwise, these use **three simulated AirSim clips of one street**, 250 frames each, where the simulator
gives the exact box of every object. The models never see those boxes. Each training ran once, so small
differences may be chance. Most of this says little about real video, which has [its own scores](#real-video).

A label is right if its class matches and it overlaps the true box by at least half. Precision is the
share of labels that are right, recall the share of objects that are found, and AP50 combines both.

The experiments use different parts of the clips, so compare rows within a table, not between tables.

### 1. Does a longer class list give better labels?

Only at eye level. The first class finder asks one question about four full frames. The newer one also
looks at zoomed-in tiles, which finds more classes from straight above. With a starter list of road
classes it finds all seven in every view.

| Class finder | Classes found, of 7<br/>(eye / high / top) | Mean AP50<br/>eye level | Mean AP50<br/>high angle | Mean AP50<br/>top-down |
|---|---|---|---|---|
| Four full frames | 5 / 4 / 4 | 0.32 | **0.40** | **0.22** |
| Zoomed-in tiles | 5 / 4 / 6 | 0.36 | **0.40** | 0.10 |
| Tiles, only classes from the starter list | 7 / 7 / 7 | **0.37** | 0.39 | 0.14 |

From above, unrelated names such as "street light" take boxes away from real objects. So tiles are
used at eye level and four full frames in the other views. Details:
[docs/results.md](docs/results.md#longer-class-lists).

### 2. Which detector works best from which view?

Mean AP50 on the last 30% of each clip, over the classes listed for that clip:

| Detector | Eye level | High angle | Top-down | Time per clip | GPU memory |
|---|---|---|---|---|---|
| **LLMDet** (default at eye level) | **0.39** | **0.87** | 0.57 | 4 to 23 min | 2.3 GB |
| OWLv2 | 0.24 | **0.87** | 0.45 | 1 to 6 min | 0.7 GB |
| RF-DETR Small, trained on real drone photos | 0.05 | 0.47 | **0.83** | 1 min or less | 0.2 GB |

RF-DETR is a clear win from straight above, with 0.98 for cars against 0.60, but it knows only cars, trucks,
buses and motorcycles. So in top-down clips it now finds those four and LLMDet the rest. In the whole
pipeline, over the full clip, that gives:

| Top-down, normal pipeline | Precision / recall | Car AP50 | Truck AP50 | Bus AP50 | Motorcycle AP50 | Time |
|---|---|---|---|---|---|---|
| LLMDet alone | 0.48 / 0.31 | 0.65 | 0.40 | 0.26 | 0.19 | 23 min |
| With the drone-photo detector | **0.70 / 0.41** | **0.96** | **0.82** | **0.61** | **0.26** | 1 min |

Trucks are found far more often, but only 54% of the truck labels are right, against 93%. The weights are not
in this repository: you train them yourself, and until then LLMDet does it all. Details:
[docs/detectors.md](docs/detectors.md#in-the-normal-pipeline).

In angled clips the pipeline uses RF-DETR Large with public weights, which needs no training:

| Angled, normal pipeline, precision / recall | LLMDet | RF-DETR Large |
|---|---|---|
| Simulated clip | 0.72 / **0.70** | **0.73** / 0.68 |
| Real clips that were kept aside (AU-AIR) | 0.13 / **0.54** | **0.24 / 0.54** |
| Detection time for the simulated clip | 18 min | **under 2 min** |

It is worse for trucks and buses, does not know vans, and found none of the 37 people in the real set (LLMDet
found 8). Details, and how to add LLMDet for those classes:
[docs/detectors.md](docs/detectors.md#rf-detr-large-with-public-weights-for-angled-clips).

### 3. Can a vision-language model find the wrong labels?

Often, yes. `check-classes` shows Qwen3.5-4B pictures of each tracked object without its label. It
doubted 43 of 56 wrong tracks and only 3 of 72 right ones. Another 117 tracks were too small or cut off
to ask about.

| Precision / recall, all classes | Before | Without doubtful labels |
|---|---|---|
| Eye level | 0.75 / 0.49 | 0.83 / 0.48 |
| High angle | 0.72 / 0.70 | 0.81 / 0.69 |
| Top-down | 0.48 / 0.31 | 0.63 / 0.31 |

It takes 2 to 3 minutes per clip and is off by default. These labels were made with the first class finder
in every view. Details: [docs/quality.md](docs/quality.md#asking-a-model-what-each-object-is).

### 4. Can a detector learn from these labels?

Yes, but less than from exact ones. RF-DETR Small was trained on the first 60% of each clip and scored
against exact labels on the last 30%. Mean AP50:

| Trained on | Frames | Eye level | High angle | Top-down |
|---|---|---|---|---|
| Exact labels | 450 | **0.44** | **0.90** | **0.65** |
| Perceptra's labels | 450 | 0.31 | 0.78 | 0.40 |
| Only those that pass the checks | 450 | 0.35 | 0.85 | 0.32 |
| Near-identical frames left out | 246 | 0.27 | 0.69 | 0.38 |

Much of the gap comes from classes that were missing from the class list. Where a class is on the list,
the result is often close. Training and test frames show the same street. Details:
[docs/training.md](docs/training.md).

### 5. Does training on more real photos fix the weak spots?

Not yet. Two trials of about 30 minutes each were judged by conditions written down beforehand. **Neither met
all of them, so the detectors in use did not change.**

| Trial, scored on real video | What got better | Why it was not used |
|---|---|---|
| RF-DETR Small for people from above | Finds 93 of 151 people instead of 45 | 1,483 wrong person boxes instead of 448, and it finds fewer trucks and motorcycles on another real set |
| RF-DETR Large on street pictures, for eye level | AP50 for cars 0.65 instead of 0.52, and faster | Just misses the condition for people (AP50 0.3507, needed 0.3511), and finds fewer of them in the simulated clip |

The clip for the first trial lacks labels for many people, so its wrong boxes are counted too high. Details:
[docs/training.md](docs/training.md#people-from-above-a-trial-on-two-sets).

### 6. Would a second model that names vehicles help?

Not at eye level. There, 23% to 50% of the vehicles are missed and only 1% to 5% have the wrong name. From straight
above, 8% to 14% have the wrong name, mostly vans and buses, so better names could help there. This was worked out
from stored boxes, and no such model was tried. Details: [docs/naming.md](docs/naming.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Results

### Default labels, by class

AP50 on the three simulated clips, over all frames:

| View | Car | Truck | Bus | Person | Motorcycle | Bicycle | Van |
|---|---|---|---|---|---|---|---|
| Eye level | 0.69 | 0.29 | 0.46 | 0.60 | 0.46 | 0 | 0 |
| High angle | 0.97 | 0.49 | 0.37 | 0.60 | 0 | 0 | 0 |
| Top-down, with your own trained detector | 0.96 | 0.82 | 0.61 | 0 | 0.26 | 0 | 0 |
| Top-down, without it | 0.65 | 0.40 | 0.26 | 0 | 0.19 | 0 | 0 |

A 0 often means that the class was not on the clip's list, so it could not be found.

### Real video

Three public sets that other people labelled by hand, one for each view. The class columns show AP50.

| View and set | Detector | Precision / recall, all classes | car | truck | motorcycle | person | Time per frame |
|---|---|---|---|---|---|---|---|
| Straight down, DRASHTI-HaOBB | LLMDet | 0.62 / 0.40 | 0.75 | 0.17 | 0.08 | no labels | 22.2 s |
| | OWLv2 | 0.69 / 0.43 | 0.78 | 0.15 | 0.13 | no labels | 7.7 s |
| | Drone-photo detector | **0.71 / 0.81** | **0.92** | **0.59** | **0.69** | no labels | 1.2 s |
| At an angle, AU-AIR | LLMDet | 0.12 / 0.46 | 0.17 | 0.53 | 0.00 | 0.01 | 7.0 s |
| | OWLv2 | 0.22 / 0.39 | 0.18 | 0.54 | 0.00 | 0.00 | 2.3 s |
| | Drone-photo detector | 0.19 / 0.32 | 0.19 | 0.10 | 0.00 | not trained for it | 0.3 s |
| Eye level, Udacity | LLMDet | 0.62 / 0.53 | **0.52** | 0.32 | not present | **0.35** | 1.1 s |
| | OWLv2 | 0.68 / 0.31 | 0.39 | 0.29 | not present | 0.00 | 0.3 s |
| | Drone-photo detector | 0.23 / 0.10 | 0.06 | 0.01 | not present | not trained for it | 0.06 s |

- **Straight down,** the detector trained on drone photos finds twice as many objects as LLMDet, in another
  country and with another drone than it was trained on.
- **AU-AIR and Udacity leave many objects without a label,** so a right label there can count as wrong. Their
  precision is lower than the true one.
- Nothing was tuned on these frames before they were scored. Sets, licences, class names and all
  scores: [docs/benchmark.md](docs/benchmark.md).

All numbers are in [docs/results.md](docs/results.md).

### Known limits

- From straight above, LLMDet misses a quarter of the cars. The better detector for that view has to be
  trained first, and about half of its truck labels are wrong
  ([docs/detectors.md](docs/detectors.md#in-the-normal-pipeline)).
- In angled clips, vans are not looked for and small people are often missed
  ([docs/detectors.md](docs/detectors.md#rf-detr-large-with-public-weights-for-angled-clips)).
- Exported datasets contain boxes only. Masks can be stored but are not exported yet.
- Two boxes of different classes that overlap almost completely are reduced to the better one
  before anything is stored, so the checks never see the strongest disagreements.
- One camera per recording. ROS bags, depth and LiDAR are not supported yet.
- The tracker also leaves out some right boxes: between 44 and 196 in each simulated
  clip ([docs/results.md](docs/results.md#what-the-tracker-leaves-out)).
- Tracks are not joined again after an object has been out of sight for more than a second.
- Class lists belong to one clip, so datasets from different clips are not merged.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Bottlenecks

What held Perceptra back, most important first. Each one has its number and what it means for you.

| Bottleneck | What we measured | What it means for you |
|---|---|---|
| **Objects are missed** | On real eye-level video, 23% to 39% of the vehicles get no box, and 1% to 5% get a wrong name. In a real clip from straight above, LLMDet finds 45 of 151 people and adds 448 wrong boxes ([naming](docs/naming.md), [training](docs/training.md#result-not-passed-so-the-detector-in-use-stays)) | Checking the labels is not enough. Also look for objects without a box |
| **The class list decides what can be found** | In the simulated top-down clip "person" was not proposed, so all 1,319 people were missed. A longer list lowers mean AP50 there from 0.22 to 0.10 ([results](docs/results.md#longer-class-lists)) | Read and correct the list before detection, and keep it short for views from above |
| **No detector works in every view** | The drone-photo detector reaches mean AP50 0.83 from straight above and 0.05 at eye level. LLMDet has 0.57 and 0.39 ([detectors](docs/detectors.md)) | Tell Perceptra the right view. For top-down clips, train the detector yourself first |
| **Vans, buses and trucks get mixed up** | In VisDrone clips at an angle, 1,494 of 1,589 wrong vehicle names are vans called cars ([naming](docs/naming.md#which-names-are-wrong)) | If you need these classes apart, check them by hand |
| **A laptop GPU with 4 GB** | The first class finder needs up to 3.5 GB, the class check 3.3 GB and training 3.6 GB | Models run one after another, and other programs must leave the GPU free |
| **LLMDet is slow** | 1.1 s per frame at eye level, 7.0 s at an angle and 22.2 s for a 4K picture from straight above ([benchmark](docs/benchmark.md)) | Plan 4 to 23 minutes for a clip of 250 frames, or use the faster detectors where they are good enough |
| **The tracker drops good boxes** | 3% to 10% of the boxes that are sure enough to start a track become no label. In the simulated eye-level clip, 196 of 267 were on real objects that had no other label ([results](docs/results.md#what-the-tracker-leaves-out)) | Some found objects are missing from the export |
| **Good real test data is rare** | AU-AIR and Udacity leave many objects unlabelled. When a person looked at 88 objects that two other public sets called wrong, 78 were right ([details](docs/paper-exploration.md)) | Precision on public sets reads too low. Label about 20 frames of your own video to know how good your labels are |
| **Simulated video misleads** | OWLv2 found 691 of 1,319 people from above in AirSim, but 7 of 151 in a real clip ([detectors](docs/detectors.md#people-from-above-owlv2-for-the-other-classes-not-used)) | Trust the scores on real video more than those from AirSim |
| **Short training did not fix it** | Two trials of about 30 minutes each missed the conditions set beforehand. One found 93 of 151 people but made 1,483 wrong boxes ([training](docs/training.md)) | The weak classes stay weak until there are more and better labelled photos |
| **Licences limit what can be used** | DRASHTI-HaOBB and KITTI forbid commercial use, and the terms of AU-AIR and VisDrone are unclear. Some strong models were left out for their licence ([list](THIRD_PARTY_LICENCES.md)) | Check the licence of every model and set before commercial use |

**A way out that did not work.** We also tried to store facts about each object and make the labels from written rules.
Only 10 of 20 rule programs written by a model were fully right, so this was stopped
([docs/paper-exploration.md](docs/paper-exploration.md)).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Roadmap

- [x] Class proposals, detection, tracking, checks and export from one command
- [x] Scores against exact labels from AirSim
- [x] Class check with a vision-language model
- [x] Comparison of detectors, and training on Perceptra's labels
- [x] Test on real footage with labels made by people
- [x] First trials of training on real photos for people from above and for eye level: not good enough yet
- [ ] A better detector from above that also knows people, bicycles and vans
- [ ] Corrections tried in CVAT itself
- [ ] Masks in the exported datasets
- [ ] ROS bags, depth cameras and LiDAR

[WIP.md](WIP.md) has the current work and [ISSUES.md](ISSUES.md) the open problems.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Documentation

| Document | What is in it |
|---|---|
| [docs/usage.md](docs/usage.md) | how to install, run, correct labels, change settings and measure quality |
| [docs/results.md](docs/results.md) | all scores |
| [docs/quality.md](docs/quality.md) | the quality checks and how well they work |
| [docs/detectors.md](docs/detectors.md) | comparison of detectors |
| [docs/benchmark.md](docs/benchmark.md) | scores on real footage that other people labelled |
| [docs/naming.md](docs/naming.md) | how much better names for vehicles could gain |
| [docs/training.md](docs/training.md) | training a detector on the labels and on real drone photos |
| [docs/data.md](docs/data.md) | where the data is and how to get it back |
| [docs/paper-exploration.md](docs/paper-exploration.md) | a research idea that was tried and stopped |
| [docs/demo.md](docs/demo.md) | showing results and making a dataset public |
| [docs/airsim_recording.md](docs/airsim_recording.md) | what to record in AirSim |
| [docs/airsim_setup.md](docs/airsim_setup.md) | AirSim settings and commands |
| [data/raw/SOURCES.md](data/raw/SOURCES.md) | where the sample clips come from |
| [FEATURES.md](FEATURES.md) | what works and how it was checked |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Licence

The code is under the Apache License 2.0 (see [LICENSE](LICENSE)). Model weights, libraries and sample
clips are not included and keep their own licences: see
[THIRD_PARTY_LICENCES.md](THIRD_PARTY_LICENCES.md) and [data/raw/SOURCES.md](data/raw/SOURCES.md).
The drone photos used for training are credited in
[docs/training.md](docs/training.md#training-on-real-drone-photos).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[forks-shield]: https://img.shields.io/github/forks/Vanthoff007/VLM-based-dataset-generation.svg?style=for-the-badge
[forks-url]: https://github.com/Vanthoff007/VLM-based-dataset-generation/forks
[stars-shield]: https://img.shields.io/github/stars/Vanthoff007/VLM-based-dataset-generation.svg?style=for-the-badge
[stars-url]: https://github.com/Vanthoff007/VLM-based-dataset-generation
[issues-shield]: https://img.shields.io/github/issues/Vanthoff007/VLM-based-dataset-generation.svg?style=for-the-badge
[issues-url]: https://github.com/Vanthoff007/VLM-based-dataset-generation/issues
[license-shield]: https://img.shields.io/github/license/Vanthoff007/VLM-based-dataset-generation.svg?style=for-the-badge
[license-url]: LICENSE
[python-shield]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[pytorch-shield]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[pytorch-url]: https://pytorch.org/
[hf-shield]: https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black
[hf-url]: https://huggingface.co/docs/transformers
[opencv-shield]: https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white
[opencv-url]: https://opencv.org/
[numpy-shield]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[numpy-url]: https://numpy.org/
[duckdb-shield]: https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black
[duckdb-url]: https://duckdb.org/
[uv-shield]: https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white
[uv-url]: https://docs.astral.sh/uv/
