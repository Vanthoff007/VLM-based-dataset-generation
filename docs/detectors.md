# Comparing detectors

Measured on 31 December 2026 and 1 January 2027 on a laptop GPU with 4 GB of memory. Unless a table
says otherwise, **the numbers come from three simulated clips of one street**, so they are a first
indication. Scores on real footage are in [benchmark.md](benchmark.md).

## OWLv2 against LLMDet

The detectors in use by default, for each view:

| View | Common road classes | Every other class on the list | Score needed to start a track |
|---|---|---|---|
| Eye level | LLMDet, full frame | LLMDet | 0.35 |
| High angle | RF-DETR Large, tiles and full frame | LLMDet, full frame only; not started for vans alone | 0.5 for RF-DETR, 0.35 for LLMDet |
| Top-down, with your own trained weights | the drone-photo detector: car, truck, bus, motorcycle | LLMDet, tiles and full frame | 0.35 |
| Top-down without them, and unknown view | LLMDet, tiles and full frame | LLMDet | 0.35 |

LLMDet is the general detector. OWLv2 got the same clips, the same class lists and the same tiles.

A detector's scores mean different things for each model, so the score at which the tracker accepts a
box was chosen for each detector and clip on the first 60% of the clip, by the mean F1 over the classes.
The results below are for the last 30%, which that choice never saw. Classes without labels count as 0.

| View and class list | Detector | Time | GPU memory | Mean AP50 | car | truck | bus | motorcycle | person | van |
|---|---|---|---|---|---|---|---|---|---|---|
| Eye level, its own list | LLMDet | 4 min | 2.3 GB | 0.39 | 0.62 | not listed | 0.59 | 0.10 | 0.64 | 0.00 |
| | OWLv2 | 1 min | 0.7 GB | 0.24 | 0.62 | not listed | 0.31 | 0.01 | 0.27 | 0.00 |
| High angle, its own list | LLMDet | 18 min | 2.2 GB | 0.87 | 0.97 | 0.97 | 0.76 | not present | 0.77 | not present |
| | OWLv2 | 6 min | 0.7 GB | 0.87 | 0.77 | 0.97 | 0.92 | not present | 0.81 | not present |
| Top-down, its own list | LLMDet | 23 min | 2.2 GB | 0.57 | 0.60 | 0.66 | 0.68 | 0.35 | not listed | not listed |
| | OWLv2 | 6 min | 0.7 GB | 0.45 | 0.90 | 0.09 | 0.31 | 0.48 | not listed | not listed |
| Top-down, seven road classes | LLMDet | 20 min | 2.3 GB | 0.29 | 0.60 | 0.49 | 0.58 | 0.32 | 0.07 | 0.00 |
| | OWLv2 | 6 min | 0.7 GB | 0.44 | 0.92 | 0.16 | 0.45 | 0.47 | 0.44 | 0.65 |

Each mean covers only the listed classes that occur in that part of the clip. With seven road classes,
bicycle counts as well: 0.00 for LLMDet and 0.04 for OWLv2.

**OWLv2 did not replace LLMDet.** The rule, set before scoring, was to switch only for a clear
win that does not make cars worse.

- **Eye level:** OWLv2 is worse. It finds few people (recall 0.27 against 0.67).
- **High angle:** equal on average, with cleaner labels for cars (precision 1.00 against 0.86), but it
  finds fewer of them (recall 0.77 against 0.97). At the tracker's present limit of 0.35 OWLv2 would
  have had a car recall of 0.98. That was only seen afterwards, so it does not count as a result; it
  shows how much depends on this limit.
- **Top-down:** much better for cars, much worse for trucks and buses.
- **If every road class matters from straight above,** including people and bicycles, OWLv2 with the seven road classes is worth a try.
  Counting classes that are not listed as 0, its mean over all seven true classes is 0.44. LLMDet with
  its own list of four reaches 0.33. Trucks are still far worse (0.16 against 0.66), and only 40% of
  its car labels are right.

**Why LLMDet lost its trucks with a longer list.** Mostly its scores, not the list itself. With seven
classes, truck AP50 from above is 0.00 at the present tracker limit of 0.35 and 0.49 at 0.20. OWLv2's
truck problem is another one: it gives trucks the wrong name with either list.

### OWLv2 with the class check

`check-classes` asks a vision-language model what each tracked object is. These numbers cover the whole
clip, including the part on which the limit was chosen. Precision / recall, all classes:

| View | LLMDet | LLMDet, without doubtful labels | OWLv2 | OWLv2, without doubtful labels |
|---|---|---|---|---|
| Eye level | 0.75 / 0.49 | 0.83 / 0.48 | 0.83 / 0.34 | 0.87 / 0.33 |
| High angle | 0.72 / 0.70 | 0.81 / 0.69 | 0.81 / 0.66 | 0.85 / 0.66 |
| Top-down | 0.48 / 0.31 | 0.63 / 0.31 | 0.61 / 0.36 | 0.74 / 0.36 |

The check helps both detectors. It found 31 of 48 wrong OWLv2 tracks and doubted 2 of 100 right ones.
Top-down, replacing the class with the model's suggestion raised truck AP50 from 0.22 to 0.66, but
elsewhere it made people and some cars worse, so it stays off.

### Using OWLv2 for one view

Put this in your own settings file. `high` and `new_track` are the limits that were chosen above.

```yaml
detect:
  by_view:
    top-down:
      model: owlv2
      weights: google/owlv2-base-patch16-ensemble
      revision: cfd3195ba4ea9592eec887ded089f4c08eff231d
      score: 0.05
track:
  by_view:
    top-down: {high: 0.3, new_track: 0.3}
```

With the seven road classes the chosen limit was 0.2. To run the comparison yourself:

```bash
uv run python tools/compare_detectors.py owlv2 <recording id>
```

## RF-DETR trained on real drone photos

A small detector was trained on real photos from above ([how](training.md#training-on-real-drone-photos))
and compared in the same way. It has never seen a simulated picture.

| View | Detector | Time | GPU memory | Mean AP50 | car | truck | bus | motorcycle | person |
|---|---|---|---|---|---|---|---|---|---|
| Top-down | LLMDet | 23 min | 2.2 GB | 0.57 | 0.60 | 0.66 | 0.68 | 0.35 | not listed |
| | RF-DETR | 1 min | 0.2 GB | **0.83** | 0.98 | 0.83 | 0.64 | 0.87 | not listed |
| High angle | LLMDet | 18 min | 2.2 GB | **0.87** | 0.97 | 0.97 | 0.76 | not present | 0.77 |
| | RF-DETR | 1 min | 0.2 GB | 0.47 | 0.87 | 0.53 | 0.46 | not present | 0.00 |
| Eye level | LLMDet | 4 min | 2.3 GB | **0.39** | 0.62 | not listed | 0.59 | 0.10 | 0.64 |
| | RF-DETR | 19 s | 0.2 GB | 0.05 | 0.23 | not listed | 0.00 | 0.00 | 0.00 |

The eye-level mean also counts vans, which neither detector found.

- **From straight above it is a clear win:** better for cars, trucks and motorcycles, slightly worse for
  buses. Of its truck labels, 42% are right. With LLMDet all were, but LLMDet found fewer of the trucks
  (66% against 93%).
- **It finds only cars, trucks, buses and motorcycles.** People and bicycles are never found, and vans
  are called cars. Over all seven classes of the clip, with 0 for the missing ones, the mean is 0.47.
  LLMDet with its own list reaches 0.33, and OWLv2 with seven classes 0.44.
- **For the other two views it is no use.** The training photos all look straight down.

### In the normal pipeline

Once its weights are on your computer, `run` uses this detector for cars, trucks, buses and motorcycles in
top-down clips. LLMDet finds every other class on the list, and is skipped if there is none. Each label records which model made it (`model` in the COCO
file).

The normal pipeline on the whole top-down AirSim clip (250 frames, with tracking and the clip's own list of
these four classes):

| Class | Precision, LLMDet | with both | Recall, LLMDet | with both | AP50, LLMDet | with both |
|---|---|---|---|---|---|---|
| car | 0.77 | **0.85** | 0.74 | **0.97** | 0.65 | **0.96** |
| truck | **0.93** | 0.54 | 0.41 | **0.89** | 0.40 | **0.82** |
| bus | 0.34 | **0.98** | **0.66** | 0.61 | 0.26 | **0.61** |
| motorcycle | 0.16 | **0.36** | **0.41** | 0.37 | 0.19 | **0.26** |
| All seven classes of the clip | 0.48 | **0.70** | 0.31 | **0.41** | 0.22 | **0.38** |

- **What got worse:** 240 truck labels are wrong, against 10 before, and a few more buses and motorcycles
  are missed.
- It takes 74 seconds and 0.2 GB of GPU memory, against 23 minutes and 2.2 GB. Lost identities fell from
  7 to 2.
- People, bicycles and vans are not on this clip's list, so they count as 0 both times.

With a longer list of all seven road classes, the other three classes did not get worse in any way that
matters. LLMDet finds hardly any of them from above, with or without the second detector:

| Seven classes on the list, AP50 | car | truck | bus | motorcycle | person | bicycle | van | Mean | Precision / recall |
|---|---|---|---|---|---|---|---|---|---|
| LLMDet | 0.65 | 0.00 | 0.21 | 0.12 | 0.00 | 0.00 | 0.00 | 0.14 | 0.52 / 0.24 |
| Both | 0.96 | 0.82 | 0.61 | 0.24 | 0.00 | 0.00 | 0.00 | **0.38** | **0.63 / 0.41** |

Of 1,319 people, both found the same 26. Of 282 bicycles, LLMDet alone found 4 and both found none. Its
79 wrong van labels are gone.

### People from above: OWLv2 for the other classes, not used

LLMDet finds almost nobody in the top-down AirSim clip, so OWLv2 was tried there instead, for the classes
that the drone-photo detector does not know. Its scores are lower, so its boxes need only 0.2 to start a
track. That limit was chosen on the AirSim clip. Both rows use the seven-class list:

| Top-down AirSim clip, right / wrong labels | person | van | bicycle | car | truck | bus | motorcycle | Precision / recall | Time |
|---|---|---|---|---|---|---|---|---|---|
| With LLMDet | 26 / 190 | 0 / 0 | 0 / 117 | 947 / 166 | 283 / 240 | 129 / 3 | 115 / 175 | 0.63 / 0.41 | 1,485 s |
| With OWLv2 | **691** / 245 | **53** / 32 | 18 / 413 | 947 / 165 | 283 / 235 | 129 / 3 | 127 / 218 | 0.63 / **0.62** | **502 s** |

There are 1,319 people, 181 vans and 282 bicycles in it. **On real footage it did not hold.** One clip of the
VisDrone-MOT validation set looks straight down and has labelled people. Every fourth frame was used, 46 in all,
with everything fixed before scoring:

| Real straight-down clip, right / wrong labels | person | van | bicycle | car | truck | bus | motorcycle | Precision / recall | Time |
|---|---|---|---|---|---|---|---|---|---|
| With LLMDet | **45** / 448 | 10 / 31 | 0 / 22 | 744 / 155 | 20 / 206 | 16 / 2 | 129 / 407 | **0.43 / 0.62** | 322 s |
| With OWLv2 | 7 / 248 | **19** / 5 | 0 / 598 | 744 / 154 | 20 / 206 | 16 / 2 | 139 / 430 | 0.37 / 0.61 | **115 s** |

It has 151 people, 136 vans, 907 cars, 20 trucks, 66 buses, 265 motorcycles and no bicycle. OWLv2 found 5% of
the people, LLMDet 30%, and most "person" labels of both are wrong. In the 60 straight-down DRASHTI pictures, which have no labels for people, 40
of its 277 "person" boxes were looked at: roughly 17 were on pedestrians, about as many on motorcycle
riders, and the rest on shadows or things. It found 11 of the 38 vans there, with 117 wrong van labels.

So LLMDet stays. **Neither model labels people from above well enough to use without checking.** To try OWLv2
on your own clips:

```yaml
detect:
  specialist:
    beside:
      model: owlv2
      weights: google/owlv2-base-patch16-ensemble
      revision: cfd3195ba4ea9592eec887ded089f4c08eff231d
      half_precision: true
      score: 0.1
      track: {high: 0.2, new_track: 0.2}  # the tracker's limits for the boxes of this model
```

**How far to trust this.** The detector was trained once, with settings fixed beforehand and without any
AirSim picture, so its weights were not chosen by these scores. The decision to use it top-down was. All of
it is one simulated street.

**To get the weights,** [train the detector yourself](training.md#training-on-real-drone-photos), which
takes about an hour. They are not published. Training writes them to `outputs/models/songdo` (127 MB), where
the pipeline looks for them. If they are not there, LLMDet finds every class and a message says so.

**To switch it off,** put this in your own settings file:

```yaml
detect:
  specialist:
    views: []
```

## RF-DETR Large with public weights, for angled clips

LLMDet needs 7 passes for each frame of an angled 720p clip, and 96 to 98% of that time is the model
itself. So a smaller detector was tried: [RF-DETR Large](https://huggingface.co/Roboflow/rf-detr-large) with
its public weights (Apache 2.0, trained on COCO, a 136 MB download, version fixed in
[default.yaml](../src/perceptra/default.yaml)). It needs no training. It knows people, bicycles, cars,
motorcycles, buses and trucks. **It does not know vans.**

Precision / recall over all classes, and the time for detection:

| Clip | LLMDet | RF-DETR Large |
|---|---|---|
| AirSim, high angle, 250 frames | 0.72 / **0.70**, 1,109 s | **0.73** / 0.68, **107 s** |
| AU-AIR, real, clips used for choosing | 0.13 / 0.44, 1,116 s | **0.17 / 0.47**, **88 s** |
| AU-AIR, real, clips kept aside | 0.13 / **0.54**, 1,116 s | **0.24 / 0.54**, **78 s** |
| AirSim, eye level, 250 frames | 0.75 / 0.49, 262 s | **0.79 / 0.60**, **98 s** |
| Udacity, real, clips used for choosing | **0.65** / 0.65, 95 s | 0.53 / **0.69**, **67 s** |
| Udacity, real, clips kept aside | **0.59** / 0.43, 95 s | 0.42 / **0.52**, **69 s** |

Vans count as cars in the AU-AIR and Udacity rows. Both sets leave many objects unlabelled, so precision reads too low
there, for both detectors.

**It is the default for angled clips only.** There it is 10 to 14 times faster and no worse overall. At
eye level it finds more but adds wrong labels, so LLMDet stays.

What gets worse at an angle, by class on the AirSim clip (AP50):

| | car | truck | bus | person |
|---|---|---|---|---|
| LLMDet | 0.96 | **0.68** | **0.55** | 0.60 |
| RF-DETR Large | 0.97 | 0.49 | 0.37 | 0.60 |

- **Small people on real footage:** it found none of the 37 people in AU-AIR. LLMDet found 8, with 269 wrong
  labels.
- **Vans and other classes:** LLMDet still looks for classes that RF-DETR does not know, but only on full
  frames, which is faster and misses small objects. For vans alone LLMDet is not started, because it found
  none on the AirSim clip that way. `run` then prints that it is not looking for them.
- A clip's list may say "pedestrian" where the detector says "person". The names in `propose.synonyms` are
  translated, and the label keeps the name on your list.

**How it was chosen.** The model size and the score limit of 0.5 were chosen on the AirSim clips and on half
of the AU-AIR and Udacity clips. The other half was kept aside and looked at once, to decide where to use
it. **So those clips are no longer untouched,** and a new choice needs new footage.

**To let LLMDet look for people and vans as well,** put this in your own settings file and keep both names on
the class list:

```yaml
detect:
  common:
    classes: [bicycle, car, motorcycle, bus, truck]   # people are left to LLMDet
    not_alone: []                                     # LLMDet may run for vans alone
    rest_mode: tiled                                  # slow, but full frames miss small objects
```

The clip then takes as long as with LLMDet alone, about 18 minutes instead of 2. Expect little: on AU-AIR, LLMDet
with tiles found 8 of 37 people and 3 of 44 vans, with 269 and 121 wrong labels. Without the line
`rest_mode: tiled` it was scored too: 6 minutes, no person and no van found on AU-AIR, and on the
AirSim clip fewer people than RF-DETR finds (recall 0.61 against 0.70). So that shortcut is not worth it.

**To switch it off** and use LLMDet with tiles for everything again:

```yaml
detect:
  common:
    views: []
```
