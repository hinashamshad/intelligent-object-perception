"""Run fixed-checkpoint ARMBench inference strategies on the verified earlier sample."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import psutil
import yaml

from scripts.tiled_comparison import RESULTS, PRIOR, SOURCE, load_module, read, save, sha

OLD = RESULTS / "tiled_inference/comparison_v1"
ARMS = {"full320": 320, "full480": 480, "targeted": 320}


def select_crop(boxes, scores, height, width):
    """Choose one window centered on the strongest eligible uncertain detection."""
    scale = 320 / max(height, width)
    small = (boxes[:, 2:] - boxes[:, :2]).min(axis=1) * scale < 32
    candidates = np.flatnonzero(small & (scores >= .03) & (scores < .25))
    if not len(candidates):
        return None
    index = candidates[np.argmax(scores[candidates])]
    x, y = (boxes[index, :2] + boxes[index, 2:]) / 2
    side = min(896, max(384, round(.38 * max(height, width))))
    w, h = min(side, width), min(side, height)
    left, top = min(max(round(x-w/2), 0), width-w), min(max(round(y-h/2), 0), height-h)
    return left, top, left+w, top+h


def offset_boxes(boxes, window):
    left, top, right, bottom = window
    boxes = boxes + boxes.new_tensor([left, top, left, top])
    boxes[:, 0::2].clamp_(left, right)
    boxes[:, 1::2].clamp_(top, bottom)
    return boxes


def merge_predictions(a, b, iou=.70):
    import torch
    from ultralytics.utils.nms import nms_boxes

    merged = {key: torch.cat((a[key], b[key])) for key in ("bboxes", "conf", "cls")}
    boxes = merged["bboxes"]
    class_offsets = merged["cls"][:, None] * (1 + boxes.max()) if len(boxes) else boxes.new_zeros((0, 1))
    keep = nms_boxes(boxes + class_offsets, merged["conf"], iou)[:300]
    return {key: values[keep] for key,values in merged.items()}


def guard():
    available = psutil.virtual_memory().available // 2**20
    if available < 1300:
        raise RuntimeError(f"Available memory {available} MiB is below 1,300 MiB")
    return available


def prepare(out):
    guard()
    manifest = OLD / "manifest.json"
    rows = read(manifest)
    previous = {Path(row["image"]).name for row in rows}
    expected = sorted([r for r in read(SOURCE / "file_manifest.json") if r["split"] == "val"],
                      key=lambda r: __import__("hashlib").sha256(("tiles-v1:" + r["image"]).encode()).digest())[:128]
    if rows != expected or len(previous) != 128:
        raise ValueError("Previous sample cannot be reproduced")
    out.mkdir(parents=True)
    for kind in ("images", "labels"):
        (out / "inputs" / kind / "val").mkdir(parents=True)
    for row in rows:
        image = Path(row["image"])
        for relative, key in ((image, "image_sha256"), (Path("labels/val") / image.with_suffix(".txt").name, "label_sha256")):
            path = out / "inputs" / relative
            shutil.copyfile(OLD / "inputs" / relative, path)
            if sha(path) != row[key]:
                raise ValueError(f"Changed input {relative}")
    shutil.copyfile(manifest, out / "manifest.json")
    (out / "development.yaml").write_text(yaml.safe_dump({
        "path": str(out / "inputs"), "train": "images/val", "val": "images/val", "names": {0:"Object"},
    }))
    commit = subprocess.run(["git","rev-parse","--verify","HEAD"], capture_output=True,text=True)
    save(out / "run_metadata.json", {"git_commit": commit.stdout.strip() if not commit.returncode else None,
         "git_status": subprocess.check_output(["git","status","--short"], text=True),
         "sample_sha256":sha(manifest), "config": ARMS, "guard_mib":1300,
         "script_sha256":sha(Path(__file__)), "seed_checkpoints": {s:v["12"]["checkpoint"] for s,v in read(PRIOR/"aggregate/results.json")["seeds"].items()}})
    save(out / "configuration_summary.json", {
        "arms":ARMS, "crop_budget":1, "selection":"highest score in [0.03,0.25), short side <32 at 320 reference",
        "crop_size":"38% of source long side, clamped to 384–896 native px", "confidence_floor":.001,
        "nms_iou":.70, "max_det":300, "warmup_batches":3, "threads":6, "batch":2,
        "budget":"median and p95 loaded-batch end-to-end latency <=4x same-seed measured full320",
        "timing":"loaded batch preprocess through final NMS, including crop read; batch elapsed shared by image count",
    })


def worker(out, seed, arm, *, crop_selector=None, run_name=None, observer=None, full_observer=None):
    os.environ["YOLO_OFFLINE"] = "true"
    import platform
    from threading import Event, Thread
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils import ops

    guard()
    info = read(out / "run_metadata.json")["seed_checkpoints"][seed]
    checkpoint = RESULTS / info["root"] / info["path"]
    if sha(checkpoint) != info["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    run = out / (run_name or f"s{seed}_{arm}")
    run.mkdir()
    monitor_stop = Event()
    pressure = Event()
    process = psutil.Process()
    resources = {"peak_rss_bytes":process.memory_info().rss, "minimum_available_bytes":psutil.virtual_memory().available}
    shapes = Counter()

    def monitor():
        low = 0
        while not monitor_stop.wait(.5):
            free = psutil.virtual_memory().available
            resources["peak_rss_bytes"] = max(resources["peak_rss_bytes"],process.memory_info().rss)
            resources["minimum_available_bytes"] = min(resources["minimum_available_bytes"],free)
            low = low + 1 if free < 350*2**20 else 0
            if low >= 6:
                pressure.set()

    class Validator(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            torch.set_num_threads(6)
            self.backend = model
            self.details = []
            self.in_crop = False
            for _ in range(3):
                model(torch.zeros(2, 3, ARMS[arm], ARMS[arm]))
            self.forward_total = 0.
            self.ticks = 0
            self.crops = 0
            def start(*_):
                self.forward_start = perf_counter()
            def finish(*_):
                self.forward_total += perf_counter()-self.forward_start
                self.ticks += 1
            model.register_forward_pre_hook(start)
            model.register_forward_hook(finish)

        def preprocess(self, batch):
            if pressure.is_set():
                raise RuntimeError("Sustained low physical memory")
            self.batch_start = perf_counter()
            self.before_forward = self.forward_total
            self.batch = super().preprocess(batch)
            shapes[str(tuple(self.batch["img"].shape[2:]))] += len(self.batch["im_file"])
            return self.batch

        def crop_predict(self, full, sample, window, raw=None):
            left, top, right, bottom = window
            if raw is None:
                raw = cv2.imdecode(np.fromfile(sample["im_file"], np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                raise ValueError(f"Unable to decode {sample['im_file']}")
            crop = raw[top:bottom,left:right]
            pixels = LetterBox(new_shape=(320,320))(image=crop)
            tensor = torch.from_numpy(np.ascontiguousarray(pixels[:,:,::-1].transpose(2,0,1)))[None].float()/255
            output = self.backend(tensor)
            decoded = (output[0] if isinstance(output, (tuple, list)) else output).clone() if observer else None
            pred = super().postprocess(output)[0]
            network_boxes = pred["bboxes"]
            boxes = ops.scale_boxes(tensor.shape[2:], network_boxes.clone(), crop.shape[:2])
            pred["bboxes"] = offset_boxes(boxes, window)
            merged = merge_predictions(full, pred)
            if observer:
                self.trace[Path(sample["im_file"]).name] = (decoded, network_boxes, boxes, pred, full, merged)
            self.crops += 1
            return merged, {"crop":window, "crop_candidates":len(pred["conf"]), "removed":len(full["conf"])+len(pred["conf"])-len(merged["conf"])}

        def postprocess(self, preds):
            if full_observer:
                self.decoded = (preds[0] if isinstance(preds, (tuple, list)) else preds).clone()
            predictions = super().postprocess(preds)
            self.details = [{} for _ in predictions]
            self.trace = {}
            if arm == "targeted":
                for i,pred in enumerate(predictions):
                    sample = self._prepare_batch(i,self.batch)
                    full = self.scale_preds(pred,sample)
                    raw = None
                    if crop_selector is None:
                        window = select_crop(full["bboxes"].numpy(),full["conf"].numpy(),*sample["ori_shape"])
                    else:
                        window, raw = crop_selector(sample)
                    if window is None:
                        continue
                    merged, self.details[i] = self.crop_predict(full,sample,window,raw)
                    ratios, (pad_x,pad_y) = sample["ratio_pad"]
                    predictions[i] = merged | {"bboxes": merged["bboxes"] * ratios[0]
                                              + merged["bboxes"].new_tensor([pad_x,pad_y,pad_x,pad_y])}
            self.batch_seconds = perf_counter()-self.batch_start
            return predictions

        def update_metrics(self,preds,batch):
            super().update_metrics(preds,batch)
            for i,pred in enumerate(preds):
                sample = self._prepare_batch(i,batch)
                pred = self.scale_preds(pred,sample)
                name = Path(sample["im_file"]).name
                seen.add(name)
                stream.write(json.dumps({"image":name,"height_width":list(sample["ori_shape"]),
                    "boxes":pred["bboxes"].tolist(),"scores":pred["conf"].tolist(),
                    "end_to_end_ms":1000*self.batch_seconds/len(preds),
                    "forward_ms":1000*(self.forward_total-self.before_forward)/len(preds),
                    **self.details[i]})+"\n")
                if observer and name in self.trace:
                    observer(name, sample["ori_shape"], self.details[i]["crop"], *self.trace[name])
                if full_observer:
                    full_observer(sample, self.decoded[i:i+1], pred)
            totals["forward_calls"] = self.ticks
            totals["crops"] = self.crops

    thread = Thread(target=monitor,daemon=True)
    thread.start()
    seen, totals = set(), Counter()
    start = perf_counter()
    try:
        with (run/"predictions.jsonl").open("x") as stream:
            metrics = YOLO(str(checkpoint)).val(validator=Validator,data=str(out/"development.yaml"),
                split="val",imgsz=ARMS[arm],device="cpu",batch=2,workers=0,conf=.001,iou=.70,
                max_det=300,rect=True,augment=False,tile=False,cache=False,nms=None,plots=False,
                save_json=False,save_txt=False,project=str(out),name=run.name,exist_ok=True)
        if seen != {Path(r["image"]).name for r in read(out/"manifest.json")}:
            raise ValueError("Incomplete sample coverage")
        save(run/"metrics.json",{key:float(value) for key,value in metrics.results_dict.items()} |
             {"checkpoint_sha256":sha(checkpoint),"effective_shapes":dict(shapes),"wall_seconds":perf_counter()-start,
              "crops":totals["crops"],"model_forward_calls":totals["forward_calls"],"torch":torch.__version__,
              "ultralytics":ultralytics.__version__,"python":sys.version,"cpu":platform.processor(),"os":platform.platform(),
              "physical_cores":psutil.cpu_count(logical=False),"logical_cores":psutil.cpu_count(),
              "ram_bytes":psutil.virtual_memory().total})
    finally:
        monitor_stop.set()
        thread.join()
        save(run/"resources.json",resources)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--worker",nargs=2)
    args=parser.parse_args()
    out=args.output.resolve()
    if args.worker:
        worker(out,*args.worker)
        return
    if not out.exists():
        prepare(out)
    for arm in ARMS:
        for seed in ("0","1","2","3"):
            if (out/f"s{seed}_{arm}/metrics.json").is_file():
                continue
            with (out/f"s{seed}_{arm}.log").open("x") as stream:
                subprocess.run([sys.executable,"-m","scripts.targeted_crop_comparison",str(out),"--worker",seed,arm],
                               stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()

