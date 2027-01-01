# Third-party licences

Perceptra downloads these when it is installed or first run. Only one small
file is copied into this repository: `tools/airsim_seg_rgbs.txt`, AirSim's table of segmentation
colours (MIT, copyright Microsoft Corporation). Licences were read from the packages and model pages on 2026-12-25. This is an
engineer's list, not legal advice.

## Model weights

| Model | Used for | Licence | Pinned revision |
|---|---|---|---|
| [iSEE-Laboratory/llmdet_base](https://huggingface.co/iSEE-Laboratory/llmdet_base) (also `_tiny`, `_large`) | Detection | Apache-2.0 | in `src/perceptra/default.yaml` |
| [Roboflow/rf-detr-large](https://huggingface.co/Roboflow/rf-detr-large) | Detection in angled clips | Apache-2.0 | in `src/perceptra/default.yaml` |
| [Roboflow/rf-detr-small](https://huggingface.co/Roboflow/rf-detr-small) | Starting point for `train` and `train-files` | Apache-2.0 | in `src/perceptra/default.yaml` |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (also `-2B`) | Class proposals and the class check | Apache-2.0 | in `src/perceptra/default.yaml` |
| [google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Second detector with `cross-check`, or main detector if chosen | Apache-2.0 | in `src/perceptra/default.yaml` |
| [openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det](https://huggingface.co/openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det) | Second detector, if chosen | Apache-2.0 | in `src/perceptra/default.yaml` |
| [facebook/sam2.1-hiera-small](https://huggingface.co/facebook/sam2.1-hiera-small) | Masks, only with `mask` | Apache-2.0 | in `src/perceptra/default.yaml` |

## Direct dependencies

| Package | Licence |
|---|---|
| accelerate | Apache-2.0 |
| av (PyAV) | BSD-3-Clause, see the note on FFmpeg |
| bitsandbytes | MIT |
| duckdb | MIT |
| huggingface_hub | Apache-2.0 |
| numpy | BSD-3-Clause and other permissive licences |
| opencv-python | Apache-2.0, see the note on FFmpeg |
| pillow | MIT-CMU |
| pyarrow | Apache-2.0 |
| pyyaml | MIT |
| supervision | MIT |
| torch | BSD-3-Clause, Apache-2.0 and other permissive licences |
| torchvision | BSD-3-Clause |
| trackers (BoT-SORT) | Apache-2.0 |
| transformers | Apache-2.0 |
| fiftyone (optional extra, not installed by default) | Apache-2.0, see the note on MongoDB |
| hatchling, pytest, pytest-cov, ruff (development only) | MIT |

## Not purely permissive, and worth knowing

- **FFmpeg inside binary wheels.** The PyAV and OpenCV wheels carry FFmpeg libraries. PyAV's
  copy reports LGPL version 3 or later, and the wheel also contains the x264 and x265 encoders,
  which are GPL. OpenCV's copy is LGPL. Perceptra encodes previews with VP9 (libvpx, BSD) and never calls x264
  or x265. This matters if you **redistribute** the wheels, for example in a container image.
  Building PyAV against your own LGPL FFmpeg avoids it.
- **MongoDB, only with the optional FiftyOne extra.** FiftyOne itself is Apache-2.0, but its package
  `fiftyone-db` brings the MongoDB server, which is under the Server Side Public License (SSPL). That is not
  an open-source licence by the usual definition. It matters if you offer the software as a service.
- **NVIDIA CUDA libraries.** The Linux build of torch installs NVIDIA's proprietary CUDA
  packages (cuBLAS, cuDNN and others). They are free to use but are not open source. The CPU
  build of torch does without them.
- **certifi** and part of **tqdm**, both indirect dependencies, are MPL-2.0.

## Left out on purpose

Ultralytics (AGPL), SAM 3, DINOv3 and VLX-Seek.
