# Would a second model that names vehicles help?

The idea: one model finds "a vehicle", and a better one says whether it is a car, a van, a truck or a
bus. Before building that, this test on 2 January 2027 measured how much it could gain **at most**. It
scores stored boxes again, with and without their names. Nothing was trained or detected anew, and no
naming model was tried.

**In short:**

| View | What would help more | Why |
|---|---|---|
| Eye level | **Finding more objects** | Vehicles not found outnumber wrongly named ones by about 5 to 50 times |
| At an angle | **Mixed.** Names in the simulated clip, finding on real video | On real video nearly all wrong names are vans called cars |
| Straight down | **Names, in two of three sets** | Few vehicles are missed there; vans and buses are often called trucks |

So a second model in every view is not worth it. A naming step for views from above could be, above all
for vans and buses. On real footage, boxes on no labelled vehicle outnumber the wrong names in every set.

## How it was counted

A vehicle is a car, van, truck or bus. A box belongs to an object if they overlap by at least half (IoU
0.5), and each box and each object is used once. Boxes with the right name are matched first, so "before"
is the same as the published scores. What is left is matched without looking at names.

- **Wrong name:** a vehicle with a box on it that has another vehicle name. Better names could fix this.
- **Not found:** no vehicle box on it. Better names cannot fix this.
- **If names were perfect / if all were found:** the best F1 that fixing only this one thing could give.
  A real naming model would stay below it.

Each view uses its default set-up: LLMDet at eye level, RF-DETR Large with public weights at an angle, and
our drone-photo detector straight down. Only the first of these knows vans. In the VisDrone clip from
straight above, LLMDet adds the vans.

## Results

Precision / recall / F1. The three shares are of all labelled vehicles.

| Set | Vehicles | Before | Names ignored | Right name | Wrong name | Not found | F1 if names were perfect | F1 if all were found |
|---|---|---|---|---|---|---|---|---|
| **Eye level** | | | | | | | | |
| AirSim | 2,181 | 0.89 / 0.46 / 0.60 | 0.97 / 0.50 / 0.66 | 46% | 5% | 50% | 0.66 | **0.95** |
| Udacity | 987 | 0.59 / 0.60 / 0.59 | 0.59 / 0.61 / 0.60 | 60% | 1% | 39% | 0.60 | **0.82** |
| KITTI, 4 clips | 1,975 | 0.73 / 0.72 / 0.73 | 0.78 / 0.77 / 0.77 | 72% | 5% | 23% | 0.77 | **0.86** |
| **At an angle** | | | | | | | | |
| AirSim | 1,978 | 0.78 / 0.73 / 0.75 | 0.92 / 0.87 / 0.89 | 73% | 13% | 13% | **0.89** | 0.83 |
| AU-AIR | 1,024 | 0.19 / 0.51 / 0.28 | 0.20 / 0.54 / 0.29 | 51% | 2% | 46% | 0.29 | **0.47** |
| VisDrone, 6 clips | 11,958 | 0.56 / 0.60 / 0.58 | 0.69 / 0.74 / 0.71 | 60% | 13% | 26% | 0.71 | **0.74** |
| **Straight down** | | | | | | | | |
| AirSim | 1,689 | 0.77 / 0.80 / 0.79 | 0.90 / 0.94 / 0.92 | 80% | 14% | 6% | **0.92** | 0.82 |
| DRASHTI | 1,283 | 0.65 / 0.87 / 0.75 | 0.71 / 0.95 / 0.81 | 87% | 8% | 5% | **0.81** | 0.77 |
| VisDrone, 1 clip | 1,129 | 0.67 / 0.70 / 0.68 | 0.75 / 0.79 / 0.77 | 70% | 9% | 21% | 0.77 | **0.81** |

Cars are most of the vehicles and mostly have the right name. The plain average over the classes gives
each class the same weight:

| Set | Right name | Wrong name | Not found |
|---|---|---|---|
| AirSim / Udacity / KITTI, eye level | 32 / 52 / 55% | 5 / 0 / 9% | 64 / 48 / 36% |
| AirSim / AU-AIR / VisDrone, at an angle | 53 / 42 / 51% | 27 / 15 / 25% | 20 / 43 / 24% |
| AirSim / DRASHTI / VisDrone, straight down | 62 / 48 / 53% | 30 / 47 / 25% | 8 / 5 / 21% |

DRASHTI has only 5 buses and 38 vans, and AU-AIR only 44 vans and 41 trucks, so their averages rest on
few objects.

### Which names are wrong

| Set | Wrong names | Most of them |
|---|---|---|
| AirSim, eye level | 99 | bus called van (25) or truck (13), truck called van (25), car called van (22) or truck (14) |
| Udacity | 8 | car called truck |
| KITTI | 95 | car called van (64), van called car (31) |
| AirSim, at an angle | 265 | **van called truck (153), bus called truck (92)** |
| AU-AIR | 23 | van called car (13) |
| VisDrone, at an angle | 1,589 | **van called car (1,494)** |
| AirSim, straight down | 232 | **van called truck (155), bus called truck (50)** |
| DRASHTI | 101 | car called truck (53), van called truck (21) or car (17) |
| VisDrone, straight down | 98 | van called car (40) or truck (20), bus called truck (38) |

If a van counts as a car, VisDrone at an angle has 93 wrong names instead of 1,589, and KITTI none. In
AirSim it changes little (265 to 253, and 232 to 225), because vans are called trucks there. So on
VisDrone at an angle, the gain is almost only for someone who needs vans apart from cars.

### Boxes

| Set | Right name | Wrong name | Second box on a vehicle | No labelled vehicle there | Overlapping pairs with different names |
|---|---|---|---|---|---|
| AirSim, eye level | 1,001 | 99 | 3 | 28 | 3 |
| Udacity | 591 | 8 | 0 | 408 | 0 |
| KITTI | 1,424 | 95 | 0 | 432 | 0 |
| AirSim, at an angle | 1,452 | 265 | 11 | 145 | 11 |
| AU-AIR | 527 | 23 | 7 | 2,183 | 0 |
| VisDrone, at an angle | 7,224 | 1,589 | 41 | 3,934 | 122 |
| AirSim, straight down | 1,359 | 232 | 18 | 161 | 13 |
| DRASHTI | 1,112 | 101 | 36 | 449 | 101 |
| VisDrone, straight down | 790 | 98 | 37 | 259 | 40 |

Keeping only the surest of two overlapping vehicle boxes changes F1 by at most 0.02 (DRASHTI, 0.81 to
0.83). On real footage, boxes with no labelled vehicle outnumber the wrong names in every set. Some are
real vehicles without a label: Udacity and AU-AIR leave many out. In DRASHTI, 89 of them lie on motorcycles.

### Could a classifier see them?

Yes. At least 83% of the wrongly named vehicles in every set are 32 pixels or longer in that very frame,
and all of them are in some frame of the same track.

### Would one vote per track be enough?

Mostly not. Tracks are linked one name at a time, so a track cannot vote over names today. Where the
labels say which boxes show the same object, a vote over the whole object was tried. This is better than
any real tracker could do:

| Set | Wrong boxes | After a perfect vote | Objects mostly named wrong |
|---|---|---|---|
| AirSim, eye level | 99 | 0 | 0 of 19 |
| KITTI | 95 | 31 | 1 of 16 |
| AirSim, at an angle | 265 | 249 | 3 of 20 |
| VisDrone, at an angle | 1,589 | 1,531 | 29 of 164 |
| AirSim, straight down | 232 | 209 | 3 of 20 |

At eye level the names flicker and a vote helps. From above the same object gets the same wrong name all
the time. **In the AirSim clips from above only three objects cause nearly all wrong names**, and all clips
show one street, so those two results are a weak sign.

### With motorcycles and bicycles

| Set | Objects | Before, F1 | Right name | Wrong name | Not found | F1 if names were perfect | F1 if all were found |
|---|---|---|---|---|---|---|---|
| AirSim, eye level | 2,744 | 0.60 | 45% | 4% | 51% | 0.65 | **0.95** |
| Udacity | 987 | 0.59 | 60% | 1% | 39% | 0.58 | **0.80** |
| KITTI | 2,875 | 0.42 | 51% | 3% | 46% | 0.44 | **0.67** |
| AirSim, at an angle | 2,145 | 0.72 | 68% | 13% | 20% | **0.86** | 0.84 |
| AU-AIR | 1,045 | 0.28 | 50% | 2% | 47% | 0.29 | **0.48** |
| VisDrone, at an angle | 17,642 | 0.51 | 51% | 11% | 39% | 0.62 | **0.75** |
| AirSim, straight down | 2,335 | 0.67 | 64% | 19% | 17% | **0.87** | 0.77 |
| DRASHTI | 2,685 | 0.76 | 81% | 5% | 15% | 0.80 | **0.84** |
| VisDrone, straight down | 1,394 | 0.59 | 66% | 7% | 27% | 0.65 | **0.74** |

Udacity has no labels for bikes, so all bike boxes count as wrong once names are ignored. In AirSim from
straight above, 217 of 282 bicycles are called motorcycles, because the detector does not know bicycles.

**People and riders:** of the bikes that were not found, 168 in AirSim at eye level, 868 in VisDrone at an
angle and 162 in KITTI have a box that says "person". No vehicle naming would fix those.

## What limits this test

- It is a ceiling. The [class check](quality.md#asking-a-model-what-each-object-is) is the nearest thing that
  exists: its suggested names helped only from straight above, and elsewhere more were wrong than right.
- The drone-photo detector's training pictures call vans cars, and RF-DETR's classes have no van either.
  Vans can therefore never get the right name from them. Udacity has no name for vans and buses, so vans
  count as cars there.
- The VisDrone and KITTI clips were taken from a separate test of tracking: every third frame of the six
  VisDrone clips, and up to 250 frames of each KITTI clip, with the normal settings. Boxes in areas that the
  sets mark as unlabelled were left out. VisDrone straight down uses every frame. The same clip at every third
  frame gives a similar picture: 77% right, 9% wrong and 13% not found.

## Run it again

[configs/naming.yaml](../configs/naming.yaml) names the stored runs. They are not in git, so put your own
there. The VisDrone clips at an angle and KITTI are not in that file, and the code that read those two sets was
deleted with a [stopped experiment](paper-exploration.md), so their numbers cannot be worked out again with this code. It needs no GPU and takes about 20 seconds.

```bash
uv run python tools/naming.py --json outputs/naming.json
```
