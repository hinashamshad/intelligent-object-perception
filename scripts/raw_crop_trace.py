"""Trace crop candidates and replay a prespecified cross-stage NMS alternative."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import yaml

from scripts.proposal_coverage import OUT as PRIOR, fixed, gradient
from scripts.targeted_crop_comparison import guard, merge_predictions, offset_boxes, worker, sha

OUT=Path("results/raw_crop_trace/comparison_v1").resolve()
POLICIES={"targeted": None, "fixed_center": fixed, "gradient_grid": gradient}


def prepare():
    guard()
    OUT.mkdir(parents=True)
    shutil.copytree(PRIOR/"inputs",OUT/"inputs",ignore=shutil.ignore_patterns("*.cache"))
    for name in ("manifest.json","run_metadata.json"):
        shutil.copyfile(PRIOR/name,OUT/name)
    for row in json.loads((OUT/"manifest.json").read_bytes()):
        image=Path(row["image"])
        label=Path("labels/val")/image.with_suffix(".txt").name
        if sha(OUT/"inputs"/image)!=row["image_sha256"] or sha(OUT/"inputs"/label)!=row["label_sha256"]:
            raise ValueError(f"Input digest differs: {image}")
    cfg=yaml.safe_load((PRIOR/"development.yaml").read_text())
    (OUT/"development.yaml").write_text(yaml.safe_dump(cfg | {"path":str(OUT/"inputs")}))
    shutil.copyfile("documentation/raw_crop_trace_protocol.md",OUT/"protocol.md")


def raw_coordinates(decoded, window):
    from ultralytics.utils.ops import xywh2xyxy
    # YOLO26n external-NMS output for one Object class is BCN, with 4 box channels and one score.
    if decoded.ndim!=3 or decoded.shape[0]!=1 or decoded.shape[1]!=5:
        raise ValueError(f"Unexpected decoded output shape {tuple(decoded.shape)}")
    width,height=window[2]-window[0],window[3]-window[1]
    gain=min(320/height,320/width)
    pad_x=round((320-round(width*gain))/2-.1)
    pad_y=round((320-round(height*gain))/2-.1)
    boxes=xywh2xyxy(decoded[0,:4,:].T)
    local=(boxes-boxes.new_tensor([pad_x,pad_y,pad_x,pad_y]))/gain
    return local,offset_boxes(local,window),gain,(pad_x,pad_y)


def pack(prediction):
    return {k:prediction[k].tolist() for k in ("bboxes","conf","cls")}


def write_trace(stream,name,shape,window,decoded,network,crop_local,crop,full,merged):
    from ultralytics.utils.nms import non_max_suppression

    local,projected,gain,pad=raw_coordinates(decoded,window)
    scores=decoded[0,4,:]
    kept, ids=non_max_suppression(decoded.clone(),.001,.70,max_det=300,multi_label=True,return_idxs=True)
    if not kept[0][:,:4].equal(network):
        raise ValueError("Crop NMS replay did not reproduce")
    start=perf_counter()
    alternative=merge_predictions(full,crop,iou=.50)
    alt_ms=(perf_counter()-start)*1000
    start=perf_counter()
    reference=merge_predictions(full,crop)
    ref_ms=(perf_counter()-start)*1000
    if not reference["bboxes"].equal(merged["bboxes"]):
        raise ValueError("Merge replay did not reproduce")
    valid=(projected[:,2:]>projected[:,:2]).all(dim=1) & projected.isfinite().all(dim=1) & scores.isfinite()
    stream.write(json.dumps({"image":name,"crop_id":0,"source_height_width":list(shape),"window":window,
        "crop_width_height":[window[2]-window[0],window[3]-window[1]],"gain":gain,"pad_xy":pad,
        "decoded_bcn_shape":list(decoded.shape),"decoded_xywh_score":decoded[0].T.tolist(),
        "raw_crop_xyxy":local.tolist(),"raw_source_clipped_xyxy":projected.tolist(),
        "raw_valid":valid.tolist(),"class_id":0,"confidence_pass_ids":(scores>.001).nonzero().flatten().tolist(),
        "crop_nms_ids":ids[0].reshape(-1).tolist(),"crop_nms_network_xyxy":network.tolist(),
        "crop_nms_local_clipped_xyxy":crop_local.tolist(),"crop_nms_source":pack(crop),"full_source":pack(full),
        "merged_070":pack(merged),"merged_050":pack(alternative),"merge_replay_ms":[ref_ms,alt_ms]},
        separators=(",",":"))+"\n")


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--worker",nargs=2)
    args=parser.parse_args()
    OUT=args.output.resolve()
    if args.worker:
        seed,policy=args.worker
        stem=f"s{seed}_{policy}"
        with gzip.open(OUT/f"{stem}_lifecycle.jsonl.gz","xt",compresslevel=1,encoding="utf-8") as f:
            worker(OUT,seed,"targeted",crop_selector=POLICIES[policy],run_name=stem,
                   observer=lambda *record: write_trace(f,*record))
        return
    if not OUT.exists():
        prepare()
    for seed in map(str,range(4)):
        for policy in POLICIES:
            stem=f"s{seed}_{policy}"
            if (OUT/stem/"metrics.json").exists():
                continue
            with (OUT/f"{stem}.log").open("x") as log:
                subprocess.run([sys.executable,"-m","scripts.raw_crop_trace","--output",str(OUT),"--worker",seed,policy],
                               stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()

