"""Run the approved three-epoch CPU pilot and time its validation passes."""

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from scripts.data_quality.materialize_approved_pilot import sha, write


def main():
    stage = Path("results/armbench_pilot_staging_v1").resolve()
    output = Path("results/armbench_pilot_yolo26n_cpu_v1").resolve()
    verification = json.loads((stage / "verification.json").read_text())
    config = yaml.safe_load((stage / "data.yaml").read_text())
    if (verification["status"] != "passed"
            or json.loads(json.dumps(config)) != verification["config"]
            or set(config) != {"path", "names", "train", "val"}):
        raise ValueError("Staged verification or split configuration changed")
    available = psutil.virtual_memory().available
    if available < 1300 * 1024**2:
        raise RuntimeError(f"Insufficient available memory before launch: {available / 1024**2:.0f} MiB")
    checkpoint = Path("yolo26n.pt").resolve(strict=True)
    model = YOLO(str(checkpoint), task="detect")
    if model.task != "detect" or model.model.yaml["scale"] != "n":
        raise ValueError("Unexpected checkpoint model or task")
    output.mkdir()
    settings = dict(data=str(stage / "data.yaml"), project=str(output), name="train",
                    epochs=3, imgsz=320, batch=1, workers=0, device="cpu", seed=0,
                    deterministic=True, optimizer="AdamW", lr0=0.0001, val=True,
                    plots=True, cache=False)
    write(output / "preflight.json", {
        "python": sys.version, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "platform": platform.platform(), "cpu": platform.processor(),
        "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
        "torch_threads": torch.get_num_threads(), "total_ram_bytes": psutil.virtual_memory().total,
        "cuda_available": torch.cuda.is_available(),
        "available_ram_bytes": available, "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint), "model_yaml": model.model.yaml,
        "dataset_yaml_sha256": sha(stage / "data.yaml"), "settings": settings,
    })
    stop = Event()
    pressure = Event()
    process = psutil.Process()
    memory = {"peak_process_rss_bytes": process.memory_info().rss,
              "minimum_system_available_bytes": available}

    def monitor():
        low_samples = 0
        while not stop.wait(0.5):
            free = psutil.virtual_memory().available
            memory["minimum_system_available_bytes"] = min(memory["minimum_system_available_bytes"], free)
            memory["peak_process_rss_bytes"] = max(memory["peak_process_rss_bytes"], process.memory_info().rss)
            low_samples = low_samples + 1 if free < 350 * 1024**2 else 0
            if low_samples >= 6:
                pressure.set()

    def check_memory(_):
        if pressure.is_set():
            raise RuntimeError("Stopped after sustained system memory below 350 MiB")

    validation_times = []
    val_start = [None]

    def start_validation(_):
        val_start[0] = perf_counter()

    def finish_validation(_):
        validation_times.append(perf_counter() - val_start[0])

    model.add_callback("on_val_start", start_validation)
    model.add_callback("on_val_end", finish_validation)
    model.add_callback("on_train_batch_start", check_memory)
    model.add_callback("on_val_batch_start", check_memory)
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    watcher = Thread(target=monitor, daemon=True)
    watcher.start()
    success = False
    try:
        metrics = model.train(**settings)
        write(output / "validation_metrics.json", {
            key: float(value) for key, value in metrics.results_dict.items()
        })
        success = True
    finally:
        stop.set()
        watcher.join()
        write(output / "resources.json", memory | {
            "started_utc": started, "ended_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": perf_counter() - start, "validation_pass_seconds": validation_times,
            "sampling_interval_seconds": 0.5, "completed": success,
        })


if __name__ == "__main__":
    main()
