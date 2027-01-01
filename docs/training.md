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
