"""Compare fixed and image-gradient crop proposals with the same one-crop budget."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import yaml

from scripts.targeted_crop_comparison import guard, read, save, sha, worker

SOURCE = Path("results/targeted_crop_inference/comparison_v1").resolve()
OUT = Path("results/proposal_coverage/comparison_v1").resolve()


def window(height, width, x, y):
    side = min(896, max(384, round(.38 * max(height, width))))
    w, h = min(side, width), min(side, height)
    left = min(max(round(x-w/2),0),width-w)
    top = min(max(round(y-h/2),0),height-h)
    return left,top,left+w,top+h


def fixed(sample):
    h,w=sample["ori_shape"]
    return window(h,w,w/2,h/2),None


def gradient(sample):
    raw=cv2.imdecode(np.fromfile(sample["im_file"],np.uint8),cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Unavailable image {sample['im_file']}")
    h,w=raw.shape[:2]
    gray=cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY),(96,96),interpolation=cv2.INTER_AREA)
    energy=np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0))+np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1))
    candidates=[window(h,w,x*w,y*h) for y in (.25,.5,.75) for x in (.25,.5,.75)]
    def score(box):
        a,b,c,d=box
        return energy[b*96//h:max(b*96//h+1,d*96//h),a*96//w:max(a*96//w+1,c*96//w)].mean()
    return max(candidates,key=score),raw


def prepare():
    guard()
    rows=read(SOURCE/"manifest.json")
    if len(rows)!=128:
        raise ValueError("Expected the original 128-frame sample")
    OUT.mkdir(parents=True)
    for kind in ("images","labels"):
        (OUT/"inputs"/kind/"val").mkdir(parents=True)
    for row in rows:
        image=Path(row["image"])
        for relative,key in ((image,"image_sha256"),(Path("labels/val")/image.with_suffix(".txt").name,"label_sha256")):
            dst=OUT/"inputs"/relative
            shutil.copyfile(SOURCE/"inputs"/relative,dst)
            if sha(dst)!=row[key]:
                raise ValueError(f"Changed source {relative}")
    for f in ("manifest.json","run_metadata.json"):
        shutil.copyfile(SOURCE/f,OUT/f)
    dataset=yaml.safe_load((SOURCE/"development.yaml").read_text())
    dataset["path"]=str(OUT/"inputs")
    (OUT/"development.yaml").write_text(yaml.safe_dump(dataset))
    save(OUT/"protocol.json",{"policies":["full320","targeted","fixed_center","gradient_grid"],
         "fixed":"one centered crop","gradient":"maximum mean Sobel magnitude on 96x96 grayscale over nine windows",
         "budget":"4 times matched full320 median and p95 loaded-batch pipeline time",
         "coverage":"at least 90% of target box area is inside the crop", "fixed_matching_confidence":.25,
         "original_test_used":False,"source_manifest_hash":sha(SOURCE/"manifest.json")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",nargs=2)
    args=parser.parse_args()
    if args.worker:
        seed,policy=args.worker
        worker(OUT,seed,"targeted",crop_selector={"fixed_center":fixed,"gradient_grid":gradient}[policy],
               run_name=f"s{seed}_{policy}")
        return
    if not OUT.exists():
        prepare()
    for policy in ("fixed_center","gradient_grid"):
        for seed in map(str,range(4)):
            if (OUT/f"s{seed}_{policy}/metrics.json").exists():
                continue
            with (OUT/f"s{seed}_{policy}.log").open("x") as log:
                subprocess.run([sys.executable,"-m","scripts.proposal_coverage","--worker",seed,policy],
                               stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()

