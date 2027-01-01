# Training a detector on the labels

Can a detector learn as much from Perceptra's labels as from exact ones? Measured on 1 January 2027 on
a laptop GPU with 4 GB of memory.

**This is a first indication only.** Training and test frames come from the same three simulated clips
of one street. Nothing here says how the trained detectors do in a place they have never seen.

## How it was done

- The model is RF-DETR Small with its public weights, trained for 1,500 steps (about 30 minutes, 1.9 GB
  of GPU memory). Settings and frames are the same for every kind of label, except where frames are
  left out.
- One model learns from all three clips together: the first 60% of each clip (150 frames). The next 10%
  is not used, so that training and test frames are not neighbours. The last 30% (75 frames per clip)
  is the test.
- All models are scored against the exact labels of the simulator.
- The settings were fixed before the first score was seen. Each training ran once, so small
  differences may be chance.

## Results

Mean AP50 over the classes that occur in the test frames:

| Trained on | Frames | Eye level | High angle | Top-down |
|---|---|---|---|---|
| Exact labels | 450 | 0.44 | 0.90 | 0.65 |
| Our labels | 450 | 0.31 | 0.78 | 0.40 |
| Our labels that pass the checks | 450 | 0.35 | 0.85 | 0.32 |
| Our labels, near-identical frames left out | 246 | 0.27 | 0.69 | 0.38 |

AP50 for each class, exact labels / our labels:

| Class | Eye level | High angle | Top-down |
|---|---|---|---|
| Car | 0.77 / 0.70 | 1.00 / 0.99 | 1.00 / 0.76 |
| Truck | 0.70 / 0.07 | 0.98 / 0.88 | 0.67 / 0.84 |
| Bus | 0.66 / 0.54 | 0.76 / 0.53 | 0.73 / 0.77 |
| Person | 0.69 / 0.69 | 0.88 / 0.71 | 0.96 / 0.00 |
| Motorcycle | 0.09 / 0.20 | not present | 0.22 / 0.41 |
| Van | 0.07 / 0.00 | not present | 0.72 / 0.00 |
| Bicycle | 0.07 / 0.00 | not present | 0.24 / 0.00 |

- **Exact labels are clearly better in every view.** A large part of the gap is classes that our labels
  lack: people, vans and bicycles seen from above were never on that clip's class list, so the detector
  cannot learn them there. Checking the class list of a clip is worth the minute it takes.
- **Where our labels cover a class, the result is often close:** cars, and people at eye level.
- **Leaving out near-identical frames made the result a little worse** in all three views, with 45%
  fewer frames and the same number of steps. It stays off by default. It still saves work when people
  correct the labels by hand.
- **Keeping only the labels that pass the checks helped in two views and hurt in one.** It raised the
  result at eye level and at the high angle, mostly for buses. Top-down it fell, for cars from 0.76 to
  0.60 and for motorcycles from 0.41 to 0.16. With one run of each, this settles nothing.

To repeat it, with the recording ids of simulated clips that have labels:

```bash
uv run perceptra train my_model <recording id> --labels ours
```

`--labels` takes `ours`, `passed` or `exact`, and `--thin` leaves out near-identical frames.

## Training on real drone photos

The top-down view was the weakest, so RF-DETR Small was also trained on real photos from above:
1,084 pictures of road junctions (3840 x 2160) with 49,862 cars, 3,080 trucks, 1,766 buses and 820
motorcycles. No AirSim frame was used for training. It took 3,000 steps, 64 minutes and 3.6 GB of GPU
memory.

The detector knows **only these four classes**. The pictures have no labels for people or bicycles, and
vans count as cars. How it compares with LLMDet is in
[detectors.md](detectors.md#rf-detr-trained-on-real-drone-photos).

To repeat it, download `test.zip` of the data set and unpack it to `data/songdo/test`. Put this in
`songdo.yaml`:

```yaml
train: {flip_vertical: true, steps: 3000}
```

```bash
uv run perceptra --config songdo.yaml train-files songdo data/songdo/test/coco_annotations.json data/songdo/test/images --classes car,bus,truck,motorcycle
```

An interrupted training goes on from its last save when the same command is run again.

**Data:** *Songdo Vision: Vehicle Annotations from High-Altitude BeV Drone Imagery in a Smart City*,
version 2, 2026, <https://doi.org/10.5281/zenodo.21728430>, licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The page names its authors. The pictures were
cropped, scaled and flipped for training. Neither the data nor the trained weights are in this
repository.

## People from above: a trial on two sets

The detector from the last section knows vehicles only, and the other models miss most people in
straight-down views. This trial checks whether the same small model can learn both. The settings, the
pictures and the rule for going on were written down before the training, in
[configs/people_from_above.yaml](../configs/people_from_above.yaml).

**The second set** is the
[Small Object Aerial Person Detection Dataset](https://doi.org/10.5281/zenodo.7740081) (CC BY 4.0),
real drone pictures with boxes around people only. We looked at pictures from each of its 12 clips:

- **Used:** 5 clips with steep views. Three are for training (1,084 pictures, about 15,000 people).
  The other two show one place in one go and are held out together. Part of that place is also in the
  training clips.
- **Left out:** 4 clips whose boxes lie on empty ground or water beside the people, and 3 filmed at a
  slant.
- **Its COCO files are unusable:** they give every picture the same file name. We read the VOC files.

People are about 14 pixels long in most of these clips, and 36 in the real test clip. Cut-outs from
this set are therefore enlarged more.

**Classes that one set does not label.** Songdo labels vehicles and the other set labels people, but
both kinds are in the pictures of both. Counting a person without a box as background would teach the
model to miss people. So for each picture, the classes its set does not label are left out of the
loss: they teach nothing there, neither right nor wrong. Vans count as cars, as in Songdo, and there is
no data for bicycles.

**The rule.** The trial takes about 30 minutes. A full training follows only if all three hold on one
real straight-down clip that no training has seen (VisDrone-MOT validation, 46 frames, 151 people):

| | Needed | Before the trial |
|---|---|---|
| People found | more than 30% | 29.8% |
| Person boxes that are right | at least 9% | 9.1% |
| AP50 of cars | at least 0.773 | 0.793 |

One clip with 151 people is little, so a pass is a reason to train longer, not a proof.

### Result: not passed, so the detector in use stays

The trial ran on 2 January 2027 with the settings and the rule above, except for one thing decided before it
began: the download stopped early, so it had 547 pictures of people instead of 1,084. They are spread over
the same three clips, and each was shown twice as often. It took 28 minutes and 3.5 GB of GPU memory.

| Real straight-down clip | Needed | In use | Trial | |
|---|---|---|---|---|
| People found, of 151 | more than 30% | 45 (29.8%) | **93 (61.6%)** | met |
| Person boxes that are right | at least 9% | 9.1% (448 wrong) | 5.9% (1,483 wrong) | **not met** |
| AP50 of cars | at least 0.773 | 0.793 | 0.802 | met |

**The vehicles got worse elsewhere.** This alone would rule the new weights out:

| Set | Class | Objects | In use: right / wrong | AP50 | Trial: right / wrong | AP50 |
|---|---|---|---|---|---|---|
| DRASHTI-HaOBB | car | 949 | 887 / 317 | 0.92 | 888 / 675 | 0.91 |
| | truck | 291 | 224 / 246 | **0.59** | 145 / 211 | 0.26 |
| | motorcycle | 1,402 | 1,056 / 286 | **0.69** | 502 / 90 | 0.33 |
| | bus | 5 | 1 / 23 | 0.02 | 0 / 36 | 0.00 |
| AirSim, top-down | car | 978 | 947 / 168 | 0.96 | 941 / 192 | 0.96 |
| | truck | 317 | 283 / 240 | **0.82** | 266 / 223 | 0.72 |
| | motorcycle | 364 | 135 / 245 | **0.26** | 60 / 49 | 0.13 |
| | bus | 213 | 129 / 3 | 0.61 | 127 / 24 | 0.58 |
| | person | 1,319 | 26 / 190 with LLMDet | 0.00 | **551 / 1,062** | 0.22 |

On every picture we had of the two held-out clips (234), it found 1,250 of 5,376 people (23%), with 1,100
wrong boxes. People there are only about 14 pixels long.

**The real test clip cannot measure precision for people.** After scoring, we looked at the wrong person
boxes. Many are on motorcycles, lamps and market goods. But in roughly a quarter of the 72 we looked at, a
person is clearly visible and has no label. The clip labels only 6 different people in all its frames and
does not mark any area as left out. So the 5.9% is too low, and so is the 9.1% from before. By how much is
not known. The share of labelled people that are found is not affected. The rule was not changed afterwards.

**What to change before another try:** a real straight-down clip in which every person is labelled, and more
weight on motorcycles and trucks, which this training partly unlearned.

### Exploratory: the trial weights for people only

**This question came up after the results above were known, so it is a hint and not a test.** The losses on
motorcycles and trucks matter only if the new weights replace the old ones. Here the detector in use keeps the
vehicles, and the trial weights look for people in place of LLMDet. Nothing was trained. The vehicle scores
stay exactly the same, as expected.

| People | Objects | LLMDet, in use: right / wrong | Precision / recall | Trial weights: right / wrong | Precision / recall |
|---|---|---|---|---|---|
| Real test clip (VisDrone) | 151 | 45 / 448 | **0.09** / 0.30 | 93 / 1,489 | 0.06 / **0.62** |
| Held-out clip 0007, 75 pictures | 1,104 | 157 / 248 | 0.39 / 0.14 | 267 / 291 | **0.48 / 0.24** |
| Held-out clip 0008, 43 pictures | 1,597 | 393 / 357 | **0.52** / 0.25 | 461 / 508 | 0.48 / **0.29** |
| AirSim, top-down | 1,319 | 26 / 190 | 0.12 / 0.02 | 551 / 1,062 | **0.34 / 0.42** |

- **Time:** on the 46 frames of the real clip, detection with LLMDet takes 322 s. The pass with the trial
  weights takes 23 s. LLMDet is still needed if vans or bicycles are on the list.
- **The held-out clips favour the trial weights,** which were trained on other clips of the same set. They were
  scored on every second picture, one by one, without tracking.
- **Wrong boxes in the real clip, looked at blind:** 30 from each set-up, mixed, without knowing which was
  which. In each, 8 of the 30 show a person without a label. Another 8 (LLMDet) and 6 (trial weights) show
  riders on two-wheelers, 3 in each are unclear, and the rest show no person. So the missing labels
  do not favour either of them, and the trial weights do make many more mistakes there.

**It is not offered as a setting.** It finds more people on every set, but on two of the three real clips a
smaller share of its boxes is right.

## Eye level: a trial on street pictures

At eye level the pipeline uses LLMDet, which finds about half of the objects on real street video. RF-DETR
Large with public weights finds more and is right less often. This trial checks whether training it on
street pictures makes it better than both. Everything below was written down before the training, in
[configs/eye_level.yaml](../configs/eye_level.yaml).

**The pictures** come from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html). Its
labels are CC BY 4.0, and the pictures are listed as CC BY 2.0. Google does not guarantee the licence of each
picture. `tools/open_images.py` fetches the label lists, chooses 8,000 pictures and stores the source and
licence of each one beside them. None of this is in the repository.

- **Chosen:** pictures with one of our vehicles and a sign of a street, such as a building or a traffic light.
  Those with the rarer classes come first, then those with many and small objects.
- **Left out:** pictures with group boxes, drawings, views from inside something, furniture, or one object
  labelled as two classes.
- **They are single photos,** mostly not from a moving camera, so what they teach may not carry over to video.

**Classes nobody checked.** People checked each picture for some classes only. Only 4,683 of the 8,000 were
checked for cars, for example, and the others may show cars without a box. So each picture teaches only the
classes that were checked in it, and the others are left out of the loss. Some checked pictures still
lack boxes, mostly for people in groups.

**The rule.** The trial takes about 30 minutes. A full training of up to 3 hours follows only if all of this
holds on Udacity (real street video from a car, 180 frames, 1,451 objects), which is never trained on:

| | Needed | LLMDet, in use | RF-DETR Large, untrained |
|---|---|---|---|
| Objects found | more than 53% | 52.9% | 59.6% |
| Boxes that are right | at least 55% | 62.4% | 47.1% |
| F1 | more than the untrained model | 0.573 | 0.526 |
| AP50 of cars | at least 0.515 | 0.515 | 0.587 |
| AP50 of people | at least 0.351 | 0.351 | 0.386 |

The score limit is chosen before that, on 1 in 20 of the Open Images pictures, which are held out for it.

```bash
python tools/open_images.py labels
python tools/open_images.py choose
python tools/open_images.py pictures
python tools/open_images.py sources
python tools/people_trial.py train eye-trial --plan configs/eye_level.yaml
python tools/eye_level_trial.py limit eye-trial
```

### Result: four of five conditions met, so LLMDet stays

The trial ran on 2 January 2027 with the settings above. It took 28 minutes and 3.0 GB of GPU memory. On the 400
held-out pictures the best score limit was 0.45.

| Udacity, 180 frames | Needed | LLMDet, in use | Untrained | Trial | |
|---|---|---|---|---|---|
| Objects found | more than 53% | 52.9% | 59.6% | 59.3% | met |
| Boxes that are right | at least 55% | 62.4% | 47.1% | 56.9% | met |
| F1 | more than 0.526 | 0.573 | 0.526 | **0.581** | met |
| AP50 of cars | at least 0.515 | 0.515 | 0.587 | **0.650** | met |
| AP50 of people | at least 0.3511 | 0.3511 | **0.386** | 0.3507 | **not met** |
| Detection, per frame | | 1.06 s | 0.82 s | 0.78 s | |

**The miss is far too small to mean anything on its own:** both found 177 of the 464 people, and the trial had
43 wrong boxes against 51. But the rule was fixed beforehand and was not changed, so the full training did not
start. The AirSim clip gives a better reason to stop, because there the training clearly cost people:

| AirSim, eye level, 250 frames | Objects | LLMDet, in use: right / wrong | AP50 | Untrained: right / wrong | AP50 | Trial: right / wrong | AP50 |
|---|---|---|---|---|---|---|---|
| person | 1,120 | 745 / 314 | 0.60 | 777 / 326 | 0.60 | 626 / 292 | 0.48 |
| car | 1,141 | 765 / 21 | 0.67 | 850 / 25 | 0.74 | 818 / 54 | 0.71 |
| truck | 469 | 88 / 34 | 0.16 | 277 / 194 | 0.48 | 227 / 31 | 0.45 |
| bus | 364 | 148 / 0 | 0.41 | 195 / 16 | 0.53 | 243 / 16 | 0.66 |
| motorcycle | 344 | 156 / 18 | 0.45 | 146 / 5 | 0.42 | 129 / 3 | 0.38 |
| bicycle | 219 | 81 / 31 | 0.31 | 71 / 60 | 0.29 | 76 / 18 | 0.34 |
| van | 207 | 0 / 75 | 0.00 | not looked for | | 0 / 28 | 0.00 |
| all | 3,864 | 1,983 / 493 | | **2,316** / 626 | | 2,119 / **442** | |
| Detection | | 233 s | | 104 s | | 102 s | |

- **What the training did:** it made the detector more careful. It gives far fewer wrong cars and trucks than
  the untrained model, and in both tests it finds fewer people.
- **Vans are still not found.** The model now knows the class, but none of the 207 in AirSim was found. In
  Udacity they are labelled as cars, so nothing can be said about them there.
- **A possible reason for the people:** some of the training pictures do not have a box for every person,
  mostly in groups, which teaches the model to leave people out. This has not been tested.

**Before another try:** check how complete the boxes for people are in the chosen pictures, and leave them out
of the loss where they are not. These two test sets have now been used for several decisions, so the next one
also needs new labelled footage at walking height.
