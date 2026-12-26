"""Run the stages in order. Stages exchange data only through the record store."""

import logging
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import cv2

from perceptra.airsim import import_airsim, is_airsim_folder
from perceptra.classes import parse_proposal, register_classes, write_class_file
from perceptra.detect import detect_recording
from perceptra.export import export_dataset, validate_dataset
from perceptra.ingest import check_view, ingest_video
from perceptra.labels import current_labels
from perceptra.models import DETECTORS, FAMILY, PROPOSERS, SEGMENTERS
from perceptra.preview import write_preview
from perceptra.quality import CHECK_LOGIC, check_recording
from perceptra.review import export_review, import_review
from perceptra.runs import run_stage
from perceptra.second import compare, mask_recording
from perceptra.store import Store
from perceptra.track import TRACK_LOGIC, track_recording

log = logging.getLogger("perceptra")
GPU_STAGES = ("propose", "detect", "second_detect", "mask")


class Pipeline:
    def __init__(self, cfg, proposers=PROPOSERS, detectors=DETECTORS,
                 segmenters=SEGMENTERS):
        self.cfg = cfg
        self.work = Path(cfg["paths"]["work"])
        self.outputs = Path(cfg["paths"]["outputs"])
        self.store = Store(self.work / "store")
        self._proposers, self._detectors = proposers, detectors
        self._segmenters = segmenters
        self._model_loaded = False

    def read(self, frame):
        image = cv2.imread(str(self.work / frame["image_path"]))
        if image is None:
            raise OSError(f"cannot read frame image {frame['image_path']}")
        return image

    @contextmanager
    def _model(self, table, settings):
        """Load a model for the duration of a block; never two at once."""
        if self._model_loaded:
            raise RuntimeError("another model is still loaded")
        if settings["model"] not in table:
            raise ValueError(f"unknown model {settings['model']!r}; known: {sorted(table)}")
        self._model_loaded = True
        model = None
        try:
            model = table[settings["model"]](settings)
            yield model
        finally:
            if model is not None:
                model.close()
            self._model_loaded = False

    def ingest(self, path, view=None):
        path = Path(path)
        fps = self.cfg["sample_fps"]
        if is_airsim_folder(path):
            if view is not None:
                raise ValueError("an AirSim folder states its own view")
            recording_id = import_airsim(path, self.store, self.work, fps,
                                         self.cfg["airsim"]["min_object_pixels"])
            stats = self.store.latest_run("ground_truth", recording_id)["stats"]
            log.info("ground truth: %d boxes; %d objects too small to count", stats["objects"],
                     stats["too_small"])
            for c in stats["unmatched_colours"]:
                log.warning("segmentation colour %s is not in the object list (%d pixels, %d frames)",
                            c["rgb"], c["pixels"], c["frames"])
            return recording_id
        if not path.is_file():
            raise ValueError(f"{path} is neither a video file nor an AirSim recording folder")
        return ingest_video(path, self.store, self.work, check_view(view), fps)

    def class_file(self, recording_id):
        name = Path(self.store.one("recordings", recording_id=recording_id)["file_name"]).stem
        return Path(self.cfg["paths"]["classes"]) / f"{name}_{recording_id}.yaml"

    def propose(self, recording_id, again=False):
        """Make sure a class file exists, and return its current version."""
        path, settings = self.class_file(recording_id), self.cfg["propose"]
        if path.exists() and not again:
            return register_classes(self.store, recording_id, path)
        frames = self.store.frames(recording_id, sampled_only=True)
        n = min(settings["frames"], len(frames))
        picked = [frames[int((k + 0.5) * len(frames) / n)] for k in range(n)]

        def work(_):
            with self._model(self._proposers, settings) as model:
                reply, prompt = model.propose([self.read(f) for f in picked],
                                              settings["max_classes"])
            return [], {"reply": reply, "prompt": prompt,
                        "frames": [f["frame_id"] for f in picked]}

        run = self._stage("propose", recording_id, work, settings)
        classes = parse_proposal(run["stats"]["reply"], settings["max_classes"])
        if path.exists():
            path.rename(path.with_name(f"{path.name}.{run['run_id']}.bak"))
        write_class_file(path, recording_id, classes)
        return register_classes(self.store, recording_id, path, run["run_id"])

    def detect(self, recording_id, class_version):
        cfg = self.cfg["detect"]
        view = self.store.one("recordings", recording_id=recording_id)["view"] or "unknown"
        settings = {k: v for k, v in cfg.items() if k != "mode_by_view"}
        settings |= {"mode": cfg["mode_by_view"][view],
                     "class_version_id": class_version["class_version_id"]}
        frames = self.store.frames(recording_id, sampled_only=True)
        classes = class_version["classes"]

        def work(run_id):
            with self._model(self._detectors, settings) as model:
                return detect_recording(model, frames, self.read, classes, settings, run_id)

        return self._stage("detect", recording_id, work, settings,
                           prompts=[c.get("prompt", c["name"]) for c in classes])

    def track(self, recording_id, detect_run_id):
        frames = self.store.frames(recording_id, sampled_only=True)
        settings = {**self.cfg["track"], "logic_version": TRACK_LOGIC}

        def work(run_id):
            found = self.store.annotations(detect_run_id)
            return track_recording(frames, found, self.read, settings, run_id)

        return self._stage("track", recording_id, work, settings, input_runs=[detect_run_id])

    def check(self, recording_id, track_run_id=None):
        """Mark every label as passed or doubtful, in records of their own."""
        track_run = self._track_run(recording_id, track_run_id)
        detect_run_id = track_run["input_runs"][0]
        view = self.store.one("recordings", recording_id=recording_id)["view"]
        settings = {"model": "rules", **self.cfg["check"], "logic_version": CHECK_LOGIC}

        def work(run_id):
            return check_recording(self.store.annotations(track_run["run_id"]),
                                   self.store.annotations(detect_run_id),
                                   self.store.frames(recording_id, sampled_only=True), view,
                                   settings, run_id)

        return self._stage("check", recording_id, work, settings, table="quality_checks",
                           input_runs=[track_run["run_id"], detect_run_id])

    def cross_check(self, recording_id):
        """Compare the labels with a second detector. Recorded only; exports do not use it."""
        track_run = self._track_run(recording_id)
        detect_run = self.store.one("runs", run_id=track_run["input_runs"][0])
        cfg = self.cfg["cross_check"]
        settings = {k: v for k, v in cfg.items() if k != "iou"}
        settings |= {k: detect_run["settings"][k] for k in (
            "mode", "tile_size", "tile_overlap", "class_version_id")}
        classes = self.store.one("class_versions",
                                 class_version_id=settings["class_version_id"])["classes"]
        frames = self.store.frames(recording_id, sampled_only=True)

        def detect(run_id):
            with self._model(self._detectors, settings) as model:
                return detect_recording(model, frames, self.read, classes, settings, run_id)

        second = self._stage("second_detect", recording_id, detect, settings,
                             prompts=[c.get("prompt", c["name"]) for c in classes])
        independent = FAMILY.get(cfg["model"]) != FAMILY.get(detect_run["settings"]["model"])

        def work(run_id):
            rows, stats = compare(self.store.annotations(track_run["run_id"]),
                                  self.store.annotations(second["run_id"]), cfg["model"],
                                  cfg["iou"], run_id)
            return rows, {**stats, "independent": independent}

        return self._stage("cross_check", recording_id, work,
                           {"model": "agreement", "iou": cfg["iou"]}, table="quality_checks",
                           input_runs=[track_run["run_id"], second["run_id"]])

    def mask(self, recording_id):
        """Store a mask for every label in force. Exports do not contain masks yet."""
        settings = self.cfg["mask"]
        track_run_id = self._track_run(recording_id)["run_id"]
        labels, reviews = current_labels(self.store, track_run_id)
        frames = self.store.frames(recording_id, sampled_only=True)

        def work(run_id):
            with self._model(self._segmenters, settings) as model:
                return mask_recording(model, frames, self.read, labels, run_id)

        return self._stage("mask", recording_id, work, settings,
                           input_runs=[track_run_id, *reviews])

    def review_export(self, recording_id, max_frames=None):
        """Write the doubtful labels and a sample of the others as a folder for CVAT."""
        settings = {**self.cfg["review"], **({"max_frames": max_frames} if max_frames else {})}
        track_run_id = self._track_run(recording_id)["run_id"]
        check_run_id = self.check(recording_id, track_run_id)["run_id"]
        return export_review(self.store, self.work, self.outputs / "review", track_run_id,
                             check_run_id, settings)

    def review_import(self, folder, source):
        """Store what a person decided. Labels already stored are not changed."""
        return import_review(self.store, folder, source, self.cfg["review"])

    def _track_run(self, recording_id, run_id=None):
        return self.store.one("runs", stage="track", recording_id=recording_id,
                              **({"run_id": run_id} if run_id else {}))

    def _stage(self, name, recording_id, work, settings, **more):
        log.info("%s: starting with %s", name, settings.get("weights", settings["model"]))
        run = run_stage(self.store, name, recording_id, work,
                        model=settings.get("weights", settings["model"]),
                        revision=settings.get("revision"), settings=settings,
                        uses_gpu=name in GPU_STAGES, **more)
        vram = f", peak GPU memory {run['peak_vram_mb']:.0f} MiB" if run["peak_vram_mb"] else ""
        log.info("%s: %s, %.1f s%s", name, "reused earlier result" if run["from_cache"]
                 else "done", run["duration_s"], vram)
        return run

    def export(self, recording_id, track_run_id=None, labels=None):
        settings = {**self.cfg["export"], **({"labels": labels} if labels else {})}
        track_run_id = self._track_run(recording_id, track_run_id)["run_id"]
        check_run_id = self.check(recording_id, track_run_id)["run_id"] \
            if settings["labels"] == "passed" else None
        return export_dataset(recording_id, self.store, self.work, self.outputs / "datasets",
                              track_run_id=track_run_id, check_run_id=check_run_id, **settings)

    def finish(self, recording_id, track_run_id=None, labels=None):
        """Export a dataset version, draw its preview and check its files."""
        version_id = self.export(recording_id, track_run_id, labels)
        folder = self.outputs / "datasets" / version_id
        counts = Counter(a["class_name"] for a in self.store.dataset_annotations(version_id))
        return {
            "dataset_version_id": version_id, "dataset": folder,
            "preview": self.preview(recording_id, version_id),
            "labels": dict(counts.most_common()),
            "problems": validate_dataset(folder, self.store),
        }

    def preview(self, recording_id, version_id):
        version = self.store.one("dataset_versions", dataset_version_id=version_id)
        classes = self.store.one("class_versions", class_version_id=version["class_version_id"])
        name = Path(self.store.one("recordings", recording_id=recording_id)["file_name"]).stem
        path = self.outputs / "previews" / f"{name}_{version_id}.webm"
        if not path.exists():
            write_preview(path, self.store.frames(recording_id, sampled_only=True),
                          self.store.dataset_annotations(version_id), self.read,
                          [c["name"] for c in classes["classes"]])
        return path

    def run(self, path, view=None, propose_again=False):
        """Take one clip or AirSim folder all the way to a checked dataset and preview."""
        recording_id = self.ingest(path, view)
        class_version = self.propose(recording_id, propose_again)
        if not class_version["approved"]:
            log.warning("class list not approved yet: check %s", self.class_file(recording_id))
        detect_run = self.detect(recording_id, class_version)
        track_run = self.track(recording_id, detect_run["run_id"])
        quality = self.check(recording_id, track_run["run_id"])["stats"]
        return {
            "recording_id": recording_id, "class_file": self.class_file(recording_id),
            "tracks": track_run["stats"]["tracks"], "quality": quality,
            **self.finish(recording_id, track_run["run_id"]),
        }
