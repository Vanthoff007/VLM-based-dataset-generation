# AirSim setup: settings and commands

The technical steps behind [airsim_recording.md](airsim_recording.md), which describes what to
record.

## 1. Settings

Put this in `Documents/AirSim/settings.json` and restart the simulator. Keep a copy of your old
file. Scene (0) and segmentation (5) must have the **same size**, and segmentation must be PNG
(`Compress: true`).

```json
{
  "SettingsVersion": 1.2,
  "SimMode": "ComputerVision",
  "Vehicles": { "Cam": { "VehicleType": "ComputerVision" } },
  "CameraDefaults": {
    "CaptureSettings": [
      { "ImageType": 0, "Width": 1280, "Height": 720, "FOV_Degrees": 80, "MotionBlurAmount": 0 },
      { "ImageType": 5, "Width": 1280, "Height": 720, "FOV_Degrees": 80 }
    ]
  },
  "Recording": {
    "RecordOnMove": false,
    "RecordInterval": 0.1,
    "Cameras": [
      { "CameraName": "0", "ImageType": 0, "PixelsAsFloat": false, "VehicleName": "Cam", "Compress": true },
      { "CameraName": "0", "ImageType": 5, "PixelsAsFloat": false, "VehicleName": "Cam", "Compress": true }
    ]
  }
}
```

`ComputerVision` mode moves the camera freely with the keyboard, without flight physics. To fly a
real drone instead, use `"SimMode": "Multirotor"`, name your drone in both `VehicleName` fields,
and set the tilt of camera 0 in the vehicle's camera settings. Record one vehicle and one camera
at a time.

If recording is slow, use 960 x 540 for both image types. An uneven frame rate is fine, because
Perceptra uses the recorded timestamps.

## 2. Give the objects their colours

Do this after every start of the simulator and before recording. Use the Python environment that
has the `airsim` package.

```bash
python tools/airsim_labels.py list
```

Find the names of the cars, people and so on in that list. Then assign classes, each with a
pattern for the names:

```bash
python tools/airsim_labels.py assign "car=Car.*" "person=Person.*"
```

Every matching object gets its own colour, and everything else becomes black. In the simulator,
press `2` to show the segmentation view and check it. `F1` lists the keys.
AirSim has 255 colours for objects.

## 3. Record

Move the camera to the start, press `R`, make the movement, and press `R` again. The recording
appears in a folder named after the time, in `Documents/AirSim`. It holds `airsim_rec.txt` and
`images/`.

## 4. Finish the folder

Name the shot (`phone`, `drone_high` or `drone_top`):

```bash
python tools/airsim_labels.py finish <recording folder> drone_high
```

This adds `labels.json` and `clip.json`. Copy the folder into `data/raw/` and give it a clear
name, such as `airsim_drone_high_01`.

## 5. Run and score

Close AirSim first if both use the same small GPU.

```bash
uv run perceptra run data/raw/airsim_drone_high_01
```

```bash
uv run perceptra eval
```

`eval` creates `class_mapping.yaml`. Link the names the model proposed to your class names, for
example `pedestrian: person`, and run `eval` again. The scores are for simulated pictures and do
not tell you the accuracy on real video.

## If something is wrong

| Message | Cause |
|---|---|
| segmentation colour ... is not in labels.json | Colours were assigned after recording, or the simulator was restarted in between. A few pixels are harmless. |
| not the same size as its scene image | Width or height differs between image types 0 and 5 |
| line ... has no segmentation image | Image type 5 is missing under `Recording`, `Cameras` |
| skipped ...: AirSim found no mesh for it | The name is a light, a sound or another object without a shape |
