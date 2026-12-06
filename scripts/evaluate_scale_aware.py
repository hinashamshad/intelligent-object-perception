"""Trace full-frame predictions from both scale-aware training arms."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from scripts.scale_aware_training import OUT
from scripts.targeted_crop_comparison import worker
from scripts.tiled_comparison import RESULTS, read, save, sha

SAMPLE = RESULTS / "targeted_crop_inference/comparison_v1"
EVAL = OUT / "evaluation"


def snapshot(seed=0):
    EVAL.mkdir()
    shutil.copytree(SAMPLE/"inputs", EVAL/"inputs", ignore=shutil.ignore_patterns("*.cache"))
    manifest = read(SAMPLE/"manifest.json")
    for row in manifest:
        image=Path(row["image"])
        label=Path("labels/val")/image.with_suffix(".txt").name
        if sha(EVAL/"inputs"/image)!=row["image_sha256"] or sha(EVAL/"inputs"/label)!=row["label_sha256"]:
            raise ValueError(f"Wrong development input: {image}")
    shutil.copyfile(SAMPLE/"manifest.json",EVAL/"manifest.json")
    info={}
    for arm in ("320","480"):
        folder=OUT/f"train{arm}"
        if not read(folder/"training_resources.json")["completed"]:
            raise ValueError(f"Training {arm} incomplete")
        record=read(folder/"checkpoints.json")["12"]
        info[arm]=record|{"root":str(folder.relative_to(RESULTS))}
    save(EVAL/"run_metadata.json",{"seed_checkpoints":info,"actual_seed":seed,"epoch":12,
        "manifest_sha256":sha(EVAL/"manifest.json"),"inference_size":320})
    cfg=yaml.safe_load((SAMPLE/"development.yaml").read_text())
    (EVAL/"development.yaml").write_text(yaml.safe_dump(cfg | {"path":str(EVAL/"inputs")}))


def trace(stream,sample,decoded,filtered):
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    if decoded.ndim!=3 or decoded.shape[:2]!=(1,5):
        raise ValueError(f"Unexpected decoded shape: {decoded.shape}")
    raw=scale_boxes(sample["imgsz"],xywh2xyxy(decoded[0,:4,:].T),sample["ori_shape"],sample["ratio_pad"])
    _,ids=non_max_suppression(decoded.clone(),.001,.70,max_det=300,multi_label=True,return_idxs=True)
    if len(ids[0])!=len(filtered["conf"]) or (len(ids[0]) and (raw[ids[0].reshape(-1)]-filtered["bboxes"]).abs().max().item()>.01):
        raise ValueError("Raw export does not replay final NMS coordinates")
    stream.write(json.dumps({"image":Path(sample["im_file"]).name,"raw_boxes":raw.tolist(),
        "raw_scores":decoded[0,4,:].tolist(),"nms_survivors":ids[0].reshape(-1).tolist()},separators=(",",":"))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("320","480"))
    args=parser.parse_args()
    if args.arm:
        with gzip.open(EVAL/f"train{args.arm}_raw.jsonl.gz","xt",compresslevel=1,encoding="utf-8") as stream:
            worker(EVAL,args.arm,"full320",run_name=f"train{args.arm}",
                   full_observer=lambda *record:trace(stream,*record))
        return
    if not EVAL.exists():
        snapshot()
    for arm in ("320","480"):
        if (EVAL/f"train{arm}/metrics.json").exists():
            continue
        with (EVAL/f"train{arm}.log").open("x") as stream:
            subprocess.run([sys.executable,"-m","scripts.evaluate_scale_aware","--arm",arm],
                           stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()

