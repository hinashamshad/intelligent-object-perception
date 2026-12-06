"""Analyze matched raw and final predictions from the scale-aware pilot."""
import csv
import gzip
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

from scripts.analyze_targeted_crops import RULES, draw, score
from scripts.evaluate_scale_aware import EVAL, OUT
from scripts.tiled_comparison import read, save
from scripts.analyze_raw_crop_trace import oracle_count

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def training_sizes():
    stage=Path("results/armbench_pilot_staging_v1")
    lengths=[]
    for row in read(stage/"file_manifest.json"):
        if row["split"]!="train":
            continue
        image=Path(row["image"])
        with Image.open(stage/image) as picture:
            w,h=picture.size
        for line in (stage/"labels/train"/image.with_suffix(".txt").name).read_text().splitlines():
            bw,bh=map(float,line.split()[-2:])
            lengths.append(min(bw*w,bh*h)*320/max(w,h))
    return lengths


def draw_raw_example(out, name, ground_truth, boxes, scores, size, tag):
    image = cv2.imdecode(np.fromfile(out / "inputs/images/val" / name, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    scale = min(1, 900 / width)
    image = cv2.resize(image, (round(width * scale), round(height * scale)))
    image = cv2.copyMakeBorder(image, 35, 0, 0, 0, cv2.BORDER_CONSTANT)
    for coords, color in zip((ground_truth, boxes), ((255, 175, 0), (0, 235, 255))):
        x1, y1, x2, y2 = np.rint(coords * scale).astype(int)
        cv2.rectangle(image, (x1, y1 + 35), (x2, y2 + 35), color, 2)
    cv2.putText(image, f"{size} px training | {name} | raw confidence {scores:.3f}",
                (7, 24), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1)
    cv2.imencode(".jpg", image)[1].tofile(out / "analysis/example_predictions" / f"{tag}.jpg")


def main():
    out=EVAL/"analysis"
    out.mkdir()
    (out/"example_predictions").mkdir()
    filename=out/"per_target.csv"
    summaries={}
    distributions={}
    decisions={}
    raw_examples={}
    candidates={}
    coverage_file=Path("results/raw_crop_trace/comparison_v1/analysis/target_lifecycle.csv")
    covered=set()
    seed=str(read(EVAL/"run_metadata.json")["actual_seed"])
    with coverage_file.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["seed"]==seed and row["covered"]=="True":
                covered.add((row["image"],int(row["target_index"])))
    with filename.open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["train_size","image","target","size","prior_crop_covered_small_miss",
                         "max_neighbor_box_iou","best_raw_iou","best_score_at_iou50","eligible_raw","eligible_after_nms","final_recovered"])
        for arm in ("320","480"):
            run=EVAL/f"train{arm}"
            with (run/"predictions.jsonl").open() as stream:
                final=[json.loads(line) for line in stream]
            stats,cases=score(EVAL,final)
            decisions[arm]=cases
            result={"final":stats,"native":read(run/"metrics.json"),"resources":read(run/"resources.json"),
                    "p50_ms":float(np.median([r["end_to_end_ms"] for r in final])),
                    "p95_ms":float(np.quantile([r["end_to_end_ms"] for r in final],.95)),
                    "fps_pipeline":1000/np.mean([r["end_to_end_ms"] for r in final])}
            counts={group:dict(targets=0,raw_matching_iou=0,score_eligible=0,after_nms_eligible=0,one_to_one_raw=0,recovered=0)
                    for group in ("small","medium","large","previously_covered","overlap_proxy_small")}
            hist={"small_best_iou":[],"small_best_score":[],"covered_best_score":[],"correct_scores":[],"incorrect_scores":[]}
            by_name={r["image"]:r for r in final}
            with gzip.open(EVAL/f"train{arm}_raw.jsonl.gz","rt") as stream:
                seen=set()
                for line in stream:
                    trace=json.loads(line)
                    name=trace["image"]
                    if name in seen:
                        raise ValueError("Duplicate raw image")
                    seen.add(name)
                    case=cases[name]
                    gt=case["gt"]
                    raw=np.asarray(trace["raw_boxes"],dtype=np.float32).reshape(-1,4)
                    raw_scores=np.asarray(trace["raw_scores"])
                    sim=RULES.iou(raw,gt)
                    qualified=(sim>=.50)&(raw_scores[:,None]>=.25)
                    surviving=np.asarray(trace["nms_survivors"],dtype=int)
                    overlaps=RULES.iou(gt,gt)
                    np.fill_diagonal(overlaps,0)
                    nearest=overlaps.max(axis=1,initial=0)
                    groups={k:[] for k in counts}
                    for i,size in enumerate(case["size"]):
                        in_covered=(name,i) in covered
                        memberships=[size]
                        if in_covered:
                            memberships.append("previously_covered")
                        if size=="small" and nearest[i]>=.30:
                            memberships.append("overlap_proxy_small")
                        best_iou=float(sim[:,i].max(initial=0))
                        best_score=float(raw_scores[sim[:,i]>=.50].max(initial=0))
                        eligible=bool(qualified[:,i].any())
                        retained=bool(qualified[surviving,i].any())
                        recovered=i in case["hits"]
                        for group in memberships:
                            groups[group].append(i)
                            target=counts[group]
                            target["targets"]+=1
                            target["raw_matching_iou"]+=best_iou>=.50
                            target["score_eligible"]+=eligible
                            target["after_nms_eligible"]+=retained
                            target["recovered"]+=recovered
                        writer.writerow([arm,name,i,size,in_covered,nearest[i],best_iou,best_score,eligible,retained,recovered])
                        if size=="small":
                            hist["small_best_iou"].append(best_iou)
                            hist["small_best_score"].append(best_score)
                            candidates.setdefault((name,i),{})[arm]=None
                            if best_iou>=.50:
                                indices=np.flatnonzero(sim[:,i]>=.50)
                                best=indices[np.argmax(raw_scores[indices])]
                                candidates[(name,i)][arm]=(gt[i],raw[best],best_score)
                        if in_covered:
                            hist["covered_best_score"].append(best_score)
                    for group,index in groups.items():
                        counts[group]["one_to_one_raw"]+=oracle_count(sim[:,index],raw_scores)
                    _, scores, matched=RULES.classify(by_name[name],gt)
                    for confidence,(target, _) in zip(scores,matched):
                        hist["correct_scores" if target is not None else "incorrect_scores"].append(float(confidence))
                if seen!=set(by_name):
                    raise ValueError("Incomplete trace")
            localized_scores=[score for iou,score in zip(hist["small_best_iou"],hist["small_best_score"]) if iou>=.50]
            summaries[arm]=result|{"decomposition":counts,
                                   "median_localized_small_score":float(np.median(localized_scores)) if localized_scores else None}
            distributions[arm]=hist
    for tag, required in (("raw_localization_gained", {"480"}), ("low_confidence_both", {"320","480"})):
        for (name,target), predictions in candidates.items():
            localized={arm: detection for arm,detection in predictions.items() if detection is not None}
            if set(localized)!=required:
                continue
            if tag=="low_confidence_both" and any(item[2]>=.25 for item in localized.values()):
                continue
            for arm, (ground_truth, box, confidence) in localized.items():
                draw_raw_example(EVAL,name,ground_truth,box,confidence,arm,f"{tag}_{arm}")
            raw_examples[tag]={"image":name,"target":target}
            break
    examples={}
    for name in decisions["320"]:
        previous,current=(decisions[a][name] for a in ("320","480"))
        targets=set(np.flatnonzero(previous["size"]=="small"))
        for tag,ids in {"small_gained":(current["hits"]-previous["hits"]) & targets,
                        "small_lost":(previous["hits"]-current["hits"]) & targets,
                        "small_missed_both":targets-previous["hits"]-current["hits"],
                        "success_both":previous["hits"]&current["hits"]}.items():
            if ids and tag not in examples:
                draw(EVAL,name,{"train320":previous,"train480":current},[min(ids)],tag+".jpg")
                (EVAL/"example_predictions"/(tag+".jpg")).rename(out/"example_predictions"/(tag+".jpg"))
                examples[tag]=name
    lengths=training_sizes()
    save(out/"comparison.json",{"arms":summaries,"training_short_side_under_16":
        {"320":sum(x<16 for x in lengths),"480":sum(x*1.5<16 for x in lengths)},"examples":examples,
        "raw_examples":raw_examples})
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    axes[0,0].hist(lengths,bins=np.arange(0,161,8))
    axes[0,0].axvline(16,color="orange")
    axes[0,0].set(title="Training boxes",xlabel="Short side at 320 px")
    axes[0,1].bar(["320","480"],[summaries[a]["final"]["overall"]["recall_at_50"] for a in ("320","480")])
    axes[0,1].set(title="Overall recall at ≥50% precision",ylabel="Recall")
    for arm,hist in distributions.items():
        axes[0,2].hist(hist["small_best_iou"],bins=np.linspace(0,1,21),histtype="step",label=arm)
        axes[1,0].hist(hist["small_best_score"],bins=np.linspace(0,1,21),histtype="step",label=arm)
        axes[1,1].hist(hist["covered_best_score"],bins=np.linspace(0,1,21),histtype="step",label=arm)
        h=read(OUT/f"train{arm}/training_resources.json")
        with (OUT/f"train{arm}/train/results.csv").open(newline="") as f:
            history=list(csv.DictReader(f))
        axes[1,2].plot([int(r["epoch"]) for r in history],[float(r["train/box_loss"]) for r in history],label=arm)
    for ax,title in zip((axes[0,2],*axes[1]),("Small object best raw IoU","Small best score at IoU ≥0.50",
                          "Previously covered misses: best score","Training box loss")):
        ax.set_title(title)
        ax.legend(title="Train size")
    fig.tight_layout()
    fig.savefig(out/"scale_comparison.png",dpi=160)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for i,arm in enumerate(("320","480")):
        groups=("small","previously_covered","overlap_proxy_small")
        rec=[summaries[arm]["decomposition"][g] for g in groups]
        axes[0].bar(np.arange(3)+i*.35,[r["recovered"]/max(r["targets"],1) for r in rec],width=.35,label=arm)
        axes[1].bar(np.arange(2)+i*.35,[summaries[arm][k] for k in ("p50_ms","p95_ms")],width=.35,label=arm)
    axes[0].set(xticks=np.arange(3)+.175,xticklabels=["Small","Prior covered","Overlap proxy"],title="Final recall at score ≥0.25")
    axes[1].set(xticks=np.arange(2)+.175,xticklabels=["P50","P95"],title="Inference latency",ylabel="ms per image")
    for ax in axes:
        ax.legend(title="Train size")
    fig.tight_layout()
    fig.savefig(out/"recovery_latency.png",dpi=160)


if __name__=="__main__":
    (EVAL/"example_predictions").mkdir(exist_ok=True)
    main()

