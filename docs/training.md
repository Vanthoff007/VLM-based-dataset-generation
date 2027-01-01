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
