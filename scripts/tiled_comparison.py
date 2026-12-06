"""Run a paired CPU development comparison with the installed tiled validator."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

RESULTS = Path("results").resolve()
PRIOR = RESULTS / "armbench_reproducibility_v1"
SOURCE = RESULTS / "armbench_pilot_staging_v1"
CONFIGS = {"full": (False, 0.20), "tile1024_o20": (1024, 0.20),
           "tile1024_o10": (1024, 0.10), "tile768_o20": (768, 0.20)}


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(output, count):
    import psutil
    budget = psutil.virtual_memory().available // 2**20
    if budget < 1300 or psutil.disk_usage(str(RESULTS)).free < 5 * 2**30:
        raise RuntimeError(f"Preflight requires 1,300 MiB available and 5 GiB free. Available RAM {budget} MiB.")
    manifest = SOURCE / "file_manifest.json"
    if sha(manifest) != "2fb56f496bec0e7aad3471c23bb7c114d13b249cda5e8f84c0f4457de1a766d7":
        raise ValueError("Validation manifest changed")
    rows = [row for row in read(manifest) if row["split"] == "val"]
    if not 1 <= count <= len(rows):
        raise ValueError("Invalid sample size")
    selected = sorted(rows, key=lambda r: hashlib.sha256(("tiles-v1:" + r["image"]).encode()).digest())[:count]
    output.mkdir(parents=True)
    for kind in ("images", "labels"):
        (output / "inputs" / kind / "val").mkdir(parents=True)
    for row in selected:
        image = Path(row["image"])
        label = Path("labels/val") / image.with_suffix(".txt").name
        for path, key in ((image, "image_sha256"), (label, "label_sha256")):
            dst = output / "inputs" / path
            shutil.copyfile(SOURCE / path, dst)
            if sha(dst) != row[key]:
                raise ValueError(f"Input hash mismatch: {path}")
    import yaml
    (output / "development.yaml").write_text(yaml.safe_dump({
        "path": str(output / "inputs"), "train": "images/val", "val": "images/val", "names": {0: "Object"},
    }))
    save(output / "manifest.json", selected)
    save(output / "protocol.json", {
        "images": count, "selection": "lowest SHA-256 of tiles-v1: plus staged relative filename",
        "configurations": CONFIGS, "epochs": [3, 12], "seeds": [0, 1, 2, 3],
        "forward_settings": {"imgsz": 320, "batch": 2, "workers": 0, "threads": 6, "conf": .001, "iou": .70},
        "budget_rule": "Per-seed and epoch P95 forward time per source at most 4x matched full-frame P95; exploratory throughput budget",
    })


def worker(output, seed, epoch, arm):
    os.environ["YOLO_OFFLINE"] = "true"
    import collections
    import platform
    import threading
    from time import perf_counter
    import numpy as np
    import psutil
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import ops

    available = psutil.virtual_memory().available
    if available < 1300 * 2**20:
        raise RuntimeError(f"Available memory below 1,300 MiB: {available // 2**20}")
    info = read(PRIOR / "aggregate/results.json")["seeds"][str(seed)][str(epoch)]["checkpoint"]
    checkpoint = RESULTS / info["root"] / info["path"]
    if sha(checkpoint) != info["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    run = output / f"s{seed}_e{epoch}_{arm}"
    run.mkdir()
    tile, overlap = CONFIGS[arm]
    prior = load_module(RESULTS / "armbench_yolo26n_resolution_320_480_v1/compare.py", "fullframe_audit")
    observed = {}
    forwards = collections.Counter()
    tiles = collections.Counter()
    warmup = 3
    original_merge = ops.merge_tiles
    stopped = threading.Event()
    pressure = threading.Event()
    process = psutil.Process()
    resources = {"peak_rss_bytes": process.memory_info().rss, "minimum_available_bytes": available}

    def monitor():
        consecutive = 0
        while not stopped.wait(0.5):
            free = psutil.virtual_memory().available
            resources["peak_rss_bytes"] = max(resources["peak_rss_bytes"], process.memory_info().rss)
            resources["minimum_available_bytes"] = min(resources["minimum_available_bytes"], free)
            consecutive = consecutive + 1 if free < 350 * 2**20 else 0
            if consecutive >= 6:
                pressure.set()

    def merge(predictions, windows, shape, iou, agnostic, max_det):
        start = perf_counter()
        result = original_merge(predictions, windows, shape, iou, agnostic, max_det)
        observed.update(windows=windows, before=sum(len(p["conf"]) for p in predictions),
                        after=len(result["conf"]), merge_seconds=perf_counter()-start)
        if preview and not preview.exists() and any(len(p["conf"]) for p in predictions):
            save(preview, {"windows": windows, "local_boxes": [p["bboxes"].tolist() for p in predictions],
                           "local_scores": [p["conf"].tolist() for p in predictions],
                           "merged_boxes": result["bboxes"].tolist(), "merged_scores": result["conf"].tolist()})
        return result

    class Validator(prior.AuditValidator):
        def init_metrics(self, model):
            torch.set_num_threads(6)
            for _ in range(warmup):
                model(torch.zeros((2, 3, 320, 320), device=self.device))
            super().init_metrics(model)

            def distribute(_model, _args, _result):
                seconds = self.timing[-1][2] / len(self.names_in_batch)
                for name in self.names_in_batch:
                    forwards[name] += seconds
                    tiles[name] += 1

            model.register_forward_hook(distribute)

        def preprocess(self, batch):
            if pressure.is_set():
                raise RuntimeError("Stopped under sustained physical-memory pressure")
            self.names_in_batch = [Path(p).name for p in batch["im_file"]]
            return super().preprocess(batch)

        def update_metrics(self, preds, batch):
            from ultralytics.models.yolo.detect.val import DetectionValidator
            DetectionValidator.update_metrics(self, preds, batch)
            for i, pred in enumerate(preds):
                sample = self._prepare_batch(i, batch)
                pred = self.scale_preds(pred, sample)
                name = Path(sample["im_file"]).name
                details = dict(observed)
                observed.clear()
                if preview and preview.exists() and "preview_image" not in resources and details:
                    resources["preview_image"] = name
                stream.write(json.dumps({
                    "image": name, "height_width": list(sample["ori_shape"]),
                    "boxes": pred["bboxes"].tolist(), "scores": pred["conf"].tolist(),
                    "forward_seconds": forwards[name], "tiles": tiles[name], **details,
                }) + "\n")
                seen.add(name)

    preview = run / "tile_preview.json" if tile else None
    seen = set()
    model = YOLO(str(checkpoint))
    if tile:
        ops.merge_tiles = merge
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    start = perf_counter()
    try:
        with (run / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            metrics = model.val(validator=Validator, data=str(output / "development.yaml"), split="val",
                                imgsz=320, device="cpu", batch=2, workers=0, conf=.001, iou=.70,
                                max_det=300, rect=True, augment=False, tile=tile, tile_overlap=overlap,
                                cache=False, nms=None, plots=False, save_json=False, save_txt=False,
                                project=str(output), name=run.name, exist_ok=True)
        wall = perf_counter()-start
        expected = {Path(row["image"]).name for row in read(output / "manifest.json")}
        if seen != expected or sum(tiles.values()) < len(expected):
            raise ValueError("Validation coverage differs from the sampled manifest")
        times = 1000*np.array(list(forwards.values()))
        result = {k: float(v) for k, v in metrics.results_dict.items()}
        p, r = result["metrics/precision(B)"], result["metrics/recall(B)"]
        save(run / "metrics.json", result | {
            "f1": 2*p*r/(p+r) if p+r else 0, "images": len(seen), "wall_seconds": wall,
            "throughput_images_s": len(seen)/wall, "mean_forward_ms": times.mean(),
            "median_forward_ms": np.median(times), "p95_forward_ms": np.quantile(times, .95),
            "tiles_per_image": sum(tiles.values())/len(seen), "checkpoint_sha256": info["sha256"],
            "python": sys.version, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "cpu": platform.processor(), "os": platform.platform(), "threads": torch.get_num_threads(),
            "logical_cores": psutil.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "total_ram_bytes": psutil.virtual_memory().total, "warmup_batches": warmup,
        })
    finally:
        stopped.set()
        watcher.join()
        ops.merge_tiles = original_merge
        save(run / "resources.json", resources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", type=int, default=128)
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker:
        seed, epoch, arm = args.worker
        worker(root, int(seed), int(epoch), arm)
        return
    if not (root / "protocol.json").exists():
        prepare(root, args.images)
    for arm in CONFIGS:
        for seed in range(4):
            for epoch in (3, 12):
                name = f"s{seed}_e{epoch}_{arm}"
                if (root / name / "metrics.json").is_file():
                    continue
                with (root / f"{name}.log").open("x") as log:
                    subprocess.run([sys.executable, __file__, str(root), "--worker", str(seed), str(epoch), arm],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()

