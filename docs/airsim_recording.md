# AirSim data to record

Three clips of 20 to 30 seconds each, all in the same scene. Start with a 5-second
clip of the phone view, and check it before recording the rest.

## The three clips

| Clip | Camera | Movement |
|---|---|---|
| Phone view | Eye level, about 1.6 m, looking ahead | Walking pace, slight shake, one slow turn |
| Angled drone view | 20 to 40 m high, tilted 35 to 45 degrees down | Slowly forward, then a gentle curve |
| Top-down drone view | 35 to 60 m high, pointing straight down | Slowly in a straight line, then hover for a few seconds |

## The scene

- A street or neighbourhood with realistic objects: at least cars and people. Trucks and buses are
  the most wanted extras, then bicycles and motorcycles. Plain grey blocks are not enough.
- About 5 to 30 of these objects in view, some near and some far.
- Some partly hidden, and some that leave the view and come back.
- Moving cars or people if possible. Parked cars and standing people are fine too.
- Clear daylight, with no rain or fog.

## What each recording contains

Required:

- Normal colour images, 1280 x 720, at 10 or more frames per second.
- The time of every frame. AirSim's own recording log has this, and the camera position too.
- One camera and one vehicle per recording.

Needed to measure accuracy:

- A segmentation image for every colour image, at the same size, saved as PNG.
- A different segmentation colour for each object, so two cars have two different colours.
  Everything that is not an object of interest is black.
- A list of which colour is which object and class, for example "this colour is car 1, a car".

The segmentation images and the colour list are what make automatic scoring possible. If they are
hard to set up, save the normal view as an ordinary video file (MP4) instead. It can be labelled,
but its accuracy cannot be measured. An AirSim recording folder without them is not accepted.

## Where to put it

Put each clip in its own folder in `data/raw/`, with a name that says which view it is.

Settings, commands and error messages are in [airsim_setup.md](airsim_setup.md).
