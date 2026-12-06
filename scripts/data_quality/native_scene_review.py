"""Decode official images at native size and compare the prior audit's selected pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.data_quality.review_smoke import save, title


def compare_features(a, b):
    finder = cv2.ORB_create(nfeatures=2500)
    ka, da = finder.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = finder.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    if da is None or db is None or len(db) < 2:
        return {"ratio_matches": 0, "geometry_inliers": 0}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    selected = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance]
    if len(selected) < 4:
        return {"ratio_matches": len(selected), "geometry_inliers": 0}
    pa = np.float32([ka[m.queryIdx].pt for m in selected])
    pb = np.float32([kb[m.trainIdx].pt for m in selected])
    _, inliers = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    accepted = np.flatnonzero(inliers.ravel()) if inliers is not None else []
    # Label spatial concentration, not provenance. A tote rim can dominate the fit.
    points = pa[accepted] if len(accepted) else []
    cells = {(min(3,int(x/a.shape[1]*4)), min(3,int(y/a.shape[0]*4))) for x,y in points}
    return {"ratio_matches": len(selected), "geometry_inliers": len(accepted),
            "inlier_cells_out_of_16": len(cells)}


def process(source, audit, output):
    output.mkdir(parents=True, exist_ok=False)
    records, sheets = [], []
    for row in audit["visual_sample"]:
        images, paths = [], []
        panes = []
        for split in ("train", "val"):
            path = source / "images" / row[split]
            data = path.read_bytes()
            if hashlib.sha256(data).digest() != hashlib.sha256(Path(row[split+"_path"]).read_bytes()).digest():
                raise ValueError(f"Native source differs from audited copy: {path}")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode source image: {path}")
            images.append(image)
            paths.append(str(path))
            h,w = image.shape[:2]
            # Save the two regions at one output pixel per native image pixel.
            crop = image[round(h*.20):round(h*.65),round(w*.19):round(w*.81)]
            rim = image[round(h*.07):round(h*.83),round(w*.03):round(w*.16)]
            name = f"{row['id']}_{split}"
            save(output / f"{name}_native_contents.png", crop)
            save(output / f"{name}_native_left_rim.png", rim)
            full = title(cv2.resize(image, (340,250)), f"{name} / {row[split]}")
            gist = cv2.resize(crop, (280,190))
            rim_panel = cv2.resize(rim, (60,190))
            panes.append(np.vstack((full,np.hstack((rim_panel,gist)))))
        sheets.append(np.hstack(panes))
        records.append({**row, "source_paths": paths,
                        "native_width_height":[[im.shape[1],im.shape[0]] for im in images],
                        **compare_features(*images)})
    for start in range(0,len(sheets),3):
        save(output / f"comparison_{start//3+1:02d}.jpg",np.vstack(sheets[start:start+3]))
    (output / "native_comparison_metrics.json").write_text(json.dumps({
        "parameters":{"orb_max_features":2500,"ratio_threshold":.75,"ransac_pixels":4,
                      "contents_xyxy_normalized":[.19,.20,.81,.65],
                      "left_rim_xyxy_normalized":[.03,.07,.16,.83]},
        "pairs":records
    },indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","audit","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    process(args.source,json.loads(args.audit.read_bytes()),args.output)
