# Benchmark on real footage

How good are Perceptra's labels on real pictures that **other people labelled by hand**? Three public
sets were scored on 1 January 2027, one for each camera view. They were used only for scoring: the
frames, the class names and every setting were fixed first, and nothing was tuned on them.

## The sets

| Set | View | Used here | Licence | Labels made by |
|---|---|---|---|---|
| [AU-AIR](https://bozcani.github.io/auairdataset) | Drone at an angle, 3 to 30 m up | the middle 40 labelled frames of each of its 8 recordings, 320 in all | Unclear: its page says CC BY, its files mention non-commercial use | people |
| [DRASHTI-HaOBB](https://doi.org/10.5281/zenodo.18278989) | Straight down, about 83 m up, roads in India | 60 single pictures (3840 x 2160) of the test part, evenly spaced, without the edited copies | CC BY-NC-ND 4.0 | see its page |
| [Udacity, dataset 2](https://github.com/udacity/self-driving-car/tree/master/annotations) | Eye level, from a car | 6 stretches of 30 frames, 180 in all | MIT | people; its page calls it incomplete |

Only scores are published here. **No picture or label of these sets is in this repository**, and no model
was trained on them.

**A fourth set, one clip only.** The single straight-down clip of the
[VisDrone-MOT](https://github.com/VisDrone/VisDrone-Dataset) validation set was used to check labels of people
from above. Its licence terms are not clear, so treat it as non-commercial. Its tricycles are ignored, and its
"pedestrian" and "people" both count as person. **Many people in it have no label**, so a person found there
may wrongly count as a mistake ([training.md](training.md#result-not-passed-so-the-detector-in-use-stays)).
The scores are in
[detectors.md](detectors.md#people-from-above-owlv2-for-the-other-classes-not-used).

**Looked at and left out:**

- **PandaSet** (eye level): the official download needs a sign-up, and the licence of the copies elsewhere
  could not be confirmed.
- **UAV-OBB** (from above): its download is behind a check for automated programs.
- **Songdo Vision** (straight down): the small drone-photo detector was trained on it, so it is no
  independent test.

How to download them again: [data.md](data.md#public-sets).

## Class names

Fixed before scoring. An object marked "ignored" counts neither for nor against a label on it.

| Set | Its name | Counted as |
|---|---|---|
| AU-AIR | Human, Car, Van, Truck, Bus, Motorbike, Bicycle | person, car, van, truck, bus, motorcycle, bicycle |
| | Trailer | ignored |
| DRASHTI-HaOBB | Sedan, SUV | car |
| | Truck, Container, Tanker, Tipper, Mixer, Trailer | truck |
| | Van, Bus, MotorCycle | van, bus, motorcycle |
| | PickUp, AutoRicksaw, Auto3WCargo | ignored |
| Udacity | car, truck, pedestrian | car, truck, person |
| | biker | ignored |
| | trafficLight | left out |

- **Vans.** Udacity has no van class and the drone-photo detector was trained on photos in which vans are
  cars. So there is also a score in which a van counts as a car, both in the labels and in the truth.
- **The Udacity labels have gaps.** In six pictures drawn with their labels before scoring, clearly visible
  people and parked cars had none. A correct label on one of those counts as wrong, so precision on this set
  is too low.
- **Buses in the Udacity set** have no class of their own either. They are probably labelled as trucks, which
  would cost truck some recall.
- **DRASHTI-HaOBB has no labels for people,** so a person found there is not scored.

## How it was scored

- Every detector got the same list of seven road classes: person, car, van, truck, bus, motorcycle and
  bicycle. The drone-photo detector got the four it knows. So this tests the detectors and the class check,
  **not** the step in which a model proposes the classes.
- The settings are the defaults in `src/perceptra/default.yaml`, chosen earlier on one simulated street.
- AU-AIR and Udacity are short stretches of video, so objects were also tracked. DRASHTI-HaOBB are single
  pictures: there is no tracking and no class check, and boxes count from the score at which the tracker
  would accept them.
- A label is right if its class matches and it overlaps the true box by at least half (IoU 0.5).
- The frames come at about 5 per second in AU-AIR and 2 per second in Udacity. Perceptra normally works
  with 10, so tracking is harder here.

**For later choices.** The scores of the normal pipeline use every clip, because nothing was chosen on them.
Settings tried afterwards may be chosen on clips 1, 3, 5 and 7 of AU-AIR and 1, 3 and 5 of the Udacity set.
Clips 2, 4, 6 and 8, and 2, 4 and 6, are kept aside and only show whether the choice holds. This was fixed before
any other setting was tried. On 1 January 2027 the clips kept aside were used once, to decide where the
[public RF-DETR](detectors.md#rf-detr-large-with-public-weights-for-angled-clips) is used. They are no longer
untouched.

## Results

"Found" are right labels, "wrong labels" are the others. AP50 is the average precision at IoU 0.5; 1.00 is
perfect. Time and memory are for the detector alone on a 4 GB RTX A500.

**In short:** no single detector is best in every view. Straight down, the small detector trained on drone
photos finds twice as many objects as LLMDet and is 19 times faster. At eye level it is useless and LLMDet is
the best of the three. At an angle all three look poor, and much of that comes from the labels of the set.

### Straight down: DRASHTI-HaOBB

| Detector | Class | Objects | Found | Wrong labels | Precision | Recall | AP50 |
|---|---|---|---|---|---|---|---|
| LLMDet | car | 949 | 788 | 213 | 0.79 | 0.83 | 0.75 |
| LLMDet | van | 38 | 10 | 108 | 0.08 | 0.26 | 0.05 |
| LLMDet | truck | 291 | 73 | 93 | 0.44 | 0.25 | 0.17 |
| LLMDet | bus | 5 | 0 | 44 | 0.00 | 0.00 | 0.00 |
| LLMDet | motorcycle | 1,402 | 204 | 208 | 0.50 | 0.15 | 0.08 |
| LLMDet | **all** | 2,685 | 1,075 | 666 | 0.62 | 0.40 | – |
| OWLv2 | car | 949 | 768 | 123 | 0.86 | 0.81 | 0.78 |
| OWLv2 | van | 38 | 18 | 54 | 0.25 | 0.47 | 0.17 |
| OWLv2 | truck | 291 | 80 | 121 | 0.40 | 0.27 | 0.15 |
| OWLv2 | bus | 5 | 0 | 30 | 0.00 | 0.00 | 0.00 |
| OWLv2 | motorcycle | 1,402 | 276 | 186 | 0.60 | 0.20 | 0.13 |
| OWLv2 | **all** | 2,685 | 1,142 | 514 | 0.69 | 0.43 | – |
| Drone-photo detector | car | 949 | 887 | 317 | 0.74 | 0.93 | 0.92 |
| Drone-photo detector | van | 38 | 0 | 0 | – | 0.00 | 0.00 |
| Drone-photo detector | truck | 291 | 224 | 246 | 0.48 | 0.77 | 0.59 |
| Drone-photo detector | bus | 5 | 1 | 23 | 0.04 | 0.20 | 0.02 |
| Drone-photo detector | motorcycle | 1,402 | 1,056 | 286 | 0.79 | 0.75 | 0.69 |
| Drone-photo detector | **all** | 2,685 | 2,168 | 872 | 0.71 | 0.81 | – |

LLMDet took 22.2 s per picture (2,254 MiB), OWLv2 7.7 s (734 MiB) and the drone-photo detector 1.2 s
(176 MiB). These are 4K pictures, so there are many tiles. This is the first independent test of the drone-photo
detector: other country, other drone, other height.

### At an angle: AU-AIR

| Detector | Class | Objects | Found | Wrong labels | Precision | Recall | AP50 |
|---|---|---|---|---|---|---|---|
| LLMDet | car | 939 | 457 | 2,650 | 0.15 | 0.49 | 0.17 |
| LLMDet | van | 44 | 3 | 121 | 0.02 | 0.07 | 0.01 |
| LLMDet | truck | 41 | 28 | 111 | 0.20 | 0.68 | 0.53 |
| LLMDet | bus | 0 | 0 | 225 | 0.00 | – | – |
| LLMDet | motorcycle | 1 | 0 | 28 | 0.00 | 0.00 | 0.00 |
| LLMDet | bicycle | 20 | 1 | 178 | 0.01 | 0.05 | 0.00 |
| LLMDet | person | 37 | 8 | 269 | 0.03 | 0.22 | 0.01 |
| LLMDet | **all** | 1,082 | 497 | 3,582 | 0.12 | 0.46 | – |
| OWLv2 | car | 939 | 380 | 1,120 | 0.25 | 0.40 | 0.18 |
| OWLv2 | van | 44 | 8 | 98 | 0.08 | 0.18 | 0.03 |
| OWLv2 | truck | 41 | 28 | 61 | 0.31 | 0.68 | 0.54 |
| OWLv2 | motorcycle | 1 | 0 | 13 | 0.00 | 0.00 | 0.00 |
| OWLv2 | bicycle | 20 | 1 | 194 | 0.01 | 0.05 | 0.00 |
| OWLv2 | person | 37 | 0 | 0 | – | 0.00 | 0.00 |
| OWLv2 | **all** | 1,082 | 417 | 1,486 | 0.22 | 0.39 | – |
| Drone-photo detector | car | 939 | 313 | 1,213 | 0.21 | 0.33 | 0.19 |
| Drone-photo detector | van | 44 | 0 | 0 | – | 0.00 | 0.00 |
| Drone-photo detector | truck | 41 | 18 | 209 | 0.08 | 0.44 | 0.10 |
| Drone-photo detector | bus | 0 | 0 | 10 | 0.00 | – | – |
| Drone-photo detector | motorcycle | 1 | 0 | 4 | 0.00 | 0.00 | 0.00 |
| Drone-photo detector | **all** | 1,025 | 331 | 1,436 | 0.19 | 0.32 | – |
| RF-DETR Large, public weights | car | 939 | 497 | 2,156 | 0.19 | 0.53 | 0.29 |
| RF-DETR Large, public weights | van | 44 | 0 | 0 | – | 0.00 | 0.00 |
| RF-DETR Large, public weights | truck | 41 | 30 | 57 | 0.34 | 0.73 | 0.39 |
| RF-DETR Large, public weights | person | 37 | 0 | 35 | 0.00 | 0.00 | 0.00 |
| RF-DETR Large, public weights | bicycle, motorcycle | 21 | 0 | 0 | – | 0.00 | 0.00 |
| RF-DETR Large, public weights | **all** | 1,082 | 527 | 2,248 | 0.19 | 0.49 | – |

The last detector was added later, and its size and score limit were chosen partly on half of these clips, so its
rows are not a test on unseen footage. Its scores for each half are in
[detectors.md](detectors.md#rf-detr-large-with-public-weights-for-angled-clips).

LLMDet took 7.0 s per frame, OWLv2 2.3 s, the drone-photo detector 0.3 s and RF-DETR Large 0.5 s.

**Read the precision here with care.** After the first scores I drew labels and truth over some frames. Many
"wrong" cars are real cars: the set leaves out most parked ones. Its boxes are also loose, so some right
labels miss the overlap of one half. With an overlap of 0.3, LLMDet finds 69% of the cars instead of 49%, 38% of
the people instead of 22% and 80% of the trucks instead of 68%. That is an extra look taken after seeing
the scores, not the score itself. Real mistakes were there too: signs called trucks, patches of road called
buses, bollards called people, and large cars cut in two at the edge of a tile.

### Eye level: Udacity

Vans count as cars here.

| Detector | Class | Objects | Found | Wrong labels | Precision | Recall | AP50 |
|---|---|---|---|---|---|---|---|
| LLMDet | car | 966 | 582 | 384 | 0.60 | 0.60 | 0.52 |
| LLMDet | truck | 21 | 9 | 27 | 0.25 | 0.43 | 0.32 |
| LLMDet | person | 464 | 177 | 51 | 0.78 | 0.38 | 0.35 |
| LLMDet | **all** | 1,451 | 768 | 462 | 0.62 | 0.53 | – |
| OWLv2 | car | 966 | 440 | 187 | 0.70 | 0.46 | 0.39 |
| OWLv2 | truck | 21 | 9 | 26 | 0.26 | 0.43 | 0.29 |
| OWLv2 | person | 464 | 0 | 0 | – | 0.00 | 0.00 |
| OWLv2 | **all** | 1,451 | 449 | 213 | 0.68 | 0.31 | – |
| Drone-photo detector | car | 966 | 94 | 241 | 0.28 | 0.10 | 0.06 |
| Drone-photo detector | truck | 21 | 3 | 86 | 0.03 | 0.14 | 0.01 |
| Drone-photo detector | **all** | 987 | 97 | 327 | 0.23 | 0.10 | – |

LLMDet took 1.1 s per frame, OWLv2 0.3 s and the drone-photo detector 0.06 s.

OWLv2 kept no person in either video set: its scores for people stay below 0.3, and tracks start at 0.35. Those
limits were set for LLMDet, so OWLv2 might do better with its own.

### Does the class check help?

Precision / recall over all classes, with vans as cars.

| Set | Detector | No check | Without doubtful labels | With suggested names |
|---|---|---|---|---|
| AU-AIR | LLMDet | 0.13 / 0.48 | 0.13 / 0.46 | 0.13 / 0.49 |
| AU-AIR | OWLv2 | 0.24 / 0.42 | 0.23 / 0.38 | 0.24 / 0.42 |
| AU-AIR | Drone-photo detector | 0.19 / 0.33 | 0.21 / 0.33 | 0.20 / 0.34 |
| Udacity | LLMDet | 0.62 / 0.53 | 0.63 / 0.50 | 0.63 / 0.53 |
| Udacity | OWLv2 | 0.68 / 0.31 | 0.69 / 0.30 | 0.68 / 0.31 |
| Udacity | Drone-photo detector | 0.23 / 0.10 | 0.32 / 0.10 | 0.38 / 0.17 |

It removes some wrong names and almost as many right ones, so on real footage it changes little. It cannot
see boxes that are missing, and a real car that the truth leaves out passes it.

