"""Analyze the paired inference experiment and render actual prediction examples."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import cv2
import matplotlib
import numpy as np

from scripts.analyze_tiled_comparison import RULES
from scripts.targeted_crop_comparison import ARMS, OLD, read, save

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def csv_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(out, records):
    groups = ("overall","small","medium","large","high_clutter","boundary")
    events = {g:RULES.bucket() for g in groups}
    totals, fixed = Counter(), Counter()
    matched = {}
    for row in records:
        name, shape = row["image"], row["height_width"]
        gt = RULES.targets(out/"inputs/labels/val"/Path(name).with_suffix(".txt").name,shape)
        sizes = RULES.sizes(gt,shape)
        h,w = shape
        edges = (gt[:,0] < .05*w)|(gt[:,1] < .05*h)|(gt[:,2] > .95*w)|(gt[:,3] > .95*h)
        clutter = len(gt) >= 13
        tags = [("overall",str(s)) + (("high_clutter",) if clutter else ()) + (("boundary",) if edge else ())
                for s,edge in zip(sizes,edges)]
        totals.update(g for t in tags for g in t)
        boxes,scores,decisions = RULES.classify(row,gt)
        hits, positives, fp_boxes = set(), Counter(), []
        for box,conf,(target,duplicate),predicted_size in zip(boxes,scores,decisions,RULES.sizes(boxes,shape)):
            if target is None:
                edge = box[0] < .05*w or box[1] < .05*h or box[2] > .95*w or box[3] > .95*h
                group = ("overall",str(predicted_size)) + (("high_clutter",) if clutter else ()) + (("boundary",) if edge else ())
            else:
                group = tags[target]
            for g in group:
                events[g][float(conf)][int(target is None)] += 1
                if conf >= .25:
                    fixed[g, "fp" if target is None else "tp"] += 1
            if conf >= .25:
                if target is None:
                    positives.update(fp=1,duplicates=int(duplicate))
                    fp_boxes.append((box,duplicate))
                else:
                    hits.add(target)
        matched[name] = {"hits":hits,"gt":gt,"size":sizes,"fp_boxes":fp_boxes,"fp":positives["fp"],
                         "duplicates":positives["duplicates"],"targets":len(gt),"crop":row.get("crop")}
    stats = {}
    for g in groups:
        precision,recall = RULES.curves(events[g],totals[g])
        eligible = recall[precision >= .50]
        tp, fp = fixed[g,"tp"],fixed[g,"fp"]
        stats[g] = {"targets":totals[g],"recall_at_50":float(eligible.max()) if eligible.size else None,
                    "tp_025":tp,"fp_025":fp,"recall_025":tp/totals[g] if totals[g] else None,
                    "precision_025":tp/(tp+fp) if tp+fp else None}
    return stats,matched


def draw(out,name,detections,targets,filename):
    image = cv2.imdecode(np.fromfile(out/"inputs/images/val"/name,np.uint8),cv2.IMREAD_COLOR)
    panels = []
    for arm,data in detections.items():
        canvas=image.copy()
        def box(coords,color):
            x,y,u,v=np.rint(coords).astype(int)
            cv2.rectangle(canvas,(x,y),(u,v),color,5)
        if data["crop"]:
            box(data["crop"],(230,180,20))
        for i in targets:
            box(data["gt"][i],(0,225,0) if i in data["hits"] else (255,100,0))
        for coords,duplicate in data["fp_boxes"]:
            box(coords,(20,145,255) if duplicate else (0,0,255))
        canvas=cv2.resize(canvas,(480,round(480*image.shape[0]/image.shape[1])))
        canvas=cv2.copyMakeBorder(canvas,32,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(canvas,f"{arm} | {name} | conf >= 0.25",(7,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        panels.append(canvas)
    cv2.imencode(".jpg",np.hstack(panels))[1].tofile(out/"example_predictions"/filename)


def plot(out,rows,key,title,filename,limit=None):
    fig,ax=plt.subplots(figsize=(8,4))
    for arm in ARMS:
        subset=[r for r in rows if r["arm"]==arm]
        ax.plot([int(r["seed"]) for r in subset],[r[key] for r in subset],marker="o",label=arm)
    ax.set(xlabel="Checkpoint seed",ylabel=title,xticks=range(4))
    if limit is not None:
        ax.plot(range(4),limit,linestyle="--",color="gray",label="4 × baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/filename,dpi=165)
    plt.close(fig)


def main(out):
    all_rows,per_image,timing_rows=[],[],[]
    examples = {}
    (out/"example_predictions").mkdir()
    for seed in map(str,range(4)):
        detections={}
        baseline=None
        expected_order=None
        for arm in ARMS:
            run=out/f"s{seed}_{arm}"
            native=read(run/"metrics.json")
            records=[json.loads(line) for line in (run/"predictions.jsonl").open()]
            order=[r["image"] for r in records]
            if baseline is None:
                expected_order=order
            if len(order)!=128 or len(set(order))!=128 or set(order)!=set(expected_order):
                raise ValueError("Sample mismatch")
            stats, detections[arm]=score(out,records)
            if stats["overall"]["targets"]!=1375 or stats["small"]["targets"]!=440:
                raise ValueError("Changed target denominator")
            if arm=="full320":
                old=read(OLD/f"s{seed}_e12_full/metrics.json")
                if any(abs(old[k]-native[k])>1e-5 for k in old if k.startswith("metrics/")):
                    raise ValueError("Full320 did not reproduce the tiled study control")
            for row in records:
                timing_rows.append({"seed":seed,"arm":arm,"image":row["image"],"end_to_end_ms":row["end_to_end_ms"],
                                   "forward_ms":row["forward_ms"],"crop_used":int("crop" in row)})
            latencies=[r["end_to_end_ms"] for r in records]
            median,p95=float(np.median(latencies)),float(np.quantile(latencies,.95))
            if baseline is None:
                baseline=(median,p95)
            stats_row={"seed":seed,"arm":arm,**{k:native[k] for k in (
                "metrics/precision(B)","metrics/recall(B)","metrics/mAP50(B)","metrics/mAP50-95(B)")},
                **{f"{g}_{k}":v for g,d in stats.items() for k,v in d.items()},
                "fp_per_image":stats["overall"]["fp_025"]/128,"median_ms":median,"mean_ms":mean(latencies),
                "p95_ms":p95,"mean_forward_ms":mean(r["forward_ms"] for r in records),
                "wall_images_per_second":128/native["wall_seconds"],"crops":sum("crop" in r for r in records),
                "model_forward_calls":64+sum("crop" in r for r in records),
                "merge_removed":sum(r.get("removed",0) for r in records),
                "peak_mib":read(run/"resources.json")["peak_rss_bytes"]/2**20,
                "budget_pass":median<=4*baseline[0] and p95<=4*baseline[1]}
            all_rows.append(stats_row)
        for name in expected_order:
            case={arm:d[name] for arm,d in detections.items()}
            a,b,c=[v["hits"] for v in case.values()]
            gt=case["full320"]["gt"]
            small={i for i,size in enumerate(case["full320"]["size"]) if size=="small"}
            options={"all_detected":a&b&c,"full480_small_only":(b-a-c)&small,
                     "targeted_small_only":(c-a-b)&small,"all_missed":set(range(len(gt)))-(a|b|c)}
            for category in ("targeted_extra_fp","targeted_duplicate"):
                if (case["targeted"]["fp"]>case["full320"]["fp"] if category=="targeted_extra_fp"
                    else case["targeted"]["duplicates"]>0):
                    options[category]=set(range(len(gt)))
            for category,indices in options.items():
                if indices and category not in examples:
                    filename=category+".jpg"
                    draw(out,name,case,sorted(indices),filename)
                    examples[category]={"file":filename,"image":name,"seed":seed,"target_indices":sorted(indices)}
            per_image.append({"seed":seed,"image":name,"targets":len(gt),**{
                f"{arm}_{key}":value for arm,data in case.items() for key,value in
                (("tp",len(data["hits"])),("fp",data["fp"]),("duplicates",data["duplicates"]))}})
    aggregate={}
    for arm in ARMS:
        rows=[r for r in all_rows if r["arm"]==arm]
        aggregate[arm]={k:{"mean":mean(v),"sd":stdev(v) if len(v)>1 else None,"n":len(v)}
                        for k in rows[0] if k not in ("seed","arm","budget_pass")
                        and (v:=[r[k] for r in rows if r[k] is not None])}
        aggregate[arm]["budget_passes"]=sum(r["budget_pass"] for r in rows)
    csv_rows(out/"metrics.csv",all_rows)
    csv_rows(out/"per_image_metrics.csv",per_image)
    csv_rows(out/"timing_results.csv",timing_rows)
    save(out/"comparison.json",{"aggregate":aggregate,"per_seed":all_rows,"examples":examples,
         "matched_precision_missing":"unreached operating points are null and excluded from descriptive means"})
    plot(out,all_rows,"overall_recall_at_50","Recall at ≥50% precision","comparison.png")
    plot(out,all_rows,"p95_ms","P95 inference pipeline time (ms per image)","latency_comparison.png",
         [4*r["p95_ms"] for r in all_rows if r["arm"]=="full320"])
    plot(out,all_rows,"small_recall_025","Small-object recall at confidence 0.25","small_object_comparison.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

