"""Classify failure stages from the traced detector and merge outputs."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import cv2
import matplotlib
import numpy as np

from scripts.analyze_targeted_crops import RULES, score
from scripts.analyze_proposal_coverage import coverage
from scripts.proposal_coverage import OUT as PRIOR, SOURCE
from scripts.raw_crop_trace import OUT, POLICIES
from scripts.tiled_comparison import read, save

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def stage(raw_overlap, raw_scores, crop_overlap, crop_scores, merge_overlap, merge_scores, recovered):
    if recovered:
        return "recovered"
    if np.any((merge_overlap >= .50) & (merge_scores >= .25)):
        return "matching_conflict"
    if np.any((crop_overlap >= .50) & (crop_scores >= .25)):
        return "cross_merge_removed"
    if np.any((raw_overlap >= .50) & (raw_scores >= .25)):
        return "crop_postprocessing_removed"
    if np.any(raw_overlap >= .50):
        return "below_operating_confidence"
    return "no_overlapping_candidate"


def oracle_count(iou, scores):
    eligible=(iou>=.5) & (scores[:,None]>=.25)
    pairs = {}

    def assign(target, visited):
        for candidate in np.flatnonzero(eligible[:,target]):
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in pairs or assign(pairs[candidate], visited):
                pairs[candidate] = target
                return True
        return False

    for target in range(eligible.shape[1]):
        assign(target,set())
    return len(pairs)


def visualize(trace, gt, index, seed, policy, filename):
    path=OUT/"inputs/images/val"/trace["image"]
    im=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    window=np.asarray(trace["window"])
    def draw(canvas, box, color, thickness=4):
        x,y,u,v=np.rint(box).astype(int)
        cv2.rectangle(canvas,(x,y),(u,v),color,thickness)
    raw=np.asarray(trace["raw_source_clipped_xyxy"],dtype=np.float32)
    scores=np.asarray(trace["decoded_xywh_score"])[:,4]
    overlap=RULES.iou(raw,gt[index:index+1])[:,0]
    closest=int(overlap.argmax())
    panels=[]
    for label in ("Ground truth and crop","Raw crop coordinates","Projected raw candidate",
                  "After crop NMS and confidence 0.25","Merged detections"):
        canvas=im.copy()
        if label=="Ground truth and crop":
            for box in gt:
                draw(canvas,box,(255,180,0),2)
            draw(canvas,window,(200,200,255))
        if label=="Raw crop coordinates":
            a,b,c,d=window
            canvas=canvas[b:d,a:c].copy()
            offsets=np.tile(window[:2],2)
            draw(canvas,gt[index]-offsets,(255,180,0))
            draw(canvas,trace["raw_crop_xyxy"][closest],(0,230,230))
        else:
            draw(canvas,gt[index],(255,180,0))
        if label=="Projected raw candidate":
            draw(canvas,raw[closest],(0,230,230))
            label+=f" s={scores[closest]:.3f}, IoU={overlap[closest]:.2f}"
        if label.startswith("After") or label.startswith("Merged"):
            data=trace["crop_nms_source" if label.startswith("After") else "merged_070"]
            for box,conf in zip(data["bboxes"],data["conf"]):
                if conf>=.25:
                    draw(canvas,box,(0,220,30))
        canvas=cv2.resize(canvas,(480,350))
        canvas=cv2.copyMakeBorder(canvas,58,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(canvas,f"{trace['image']} / crop 0 / seed {seed} epoch 12 / {policy}",(8,20),
                    cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(canvas,label,(8,43),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        panels.append(canvas)
    panels.append(np.zeros_like(panels[0]))
    cv2.imencode(".jpg",np.vstack((np.hstack(panels[:3]),np.hstack(panels[3:]))))[1].tofile(filename)


def array(boxes):
    return np.asarray(boxes,dtype=np.float32).reshape(-1,4)


def load_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def report():
    out=OUT/"analysis"
    out.mkdir()
    original={(str(r["seed"]),r["policy"]):r for r in read(PRIOR/"comparison.json")["rows"]}
    runs=[]
    examples={}
    lifecycle=out/"target_lifecycle.csv"
    with lifecycle.open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["seed","policy","image","target_index","covered","raw_candidates","best_raw_iou",
                         "highest_conf_at_iou_050","overlap_below_export_floor","valid_raw_025",
                         "crop_iou_025","merged_iou_025","outcome"])
        for seed in map(str,range(4)):
            base=load_jsonl(SOURCE/f"s{seed}_full320/predictions.jsonl")
            base_score, base_match=score(OUT,base)
            for policy in POLICIES:
                stem=f"s{seed}_{policy}"
                run=OUT/stem
                records=load_jsonl(run/"predictions.jsonl")
                scored,matches=score(OUT,records)
                old=original[seed,policy]
                native=read(run/"metrics.json")
                if scored["overall"]["recall_at_50"]!=old["overall_at_50"] or abs(native["metrics/mAP50-95(B)"]-old["map50_95"])>1e-7:
                    raise ValueError(f"Historical metrics changed in {stem}")
                count=Counter()
                alt_records={r["image"]:r.copy() for r in records}
                premerge_records={r["image"]:r.copy() for r in records}
                merge_times=[]
                candidate_hist=np.zeros((2,10),dtype=int)
                with gzip.open(OUT/f"{stem}_lifecycle.jsonl.gz","rt",encoding="utf-8") as traces:
                    for line in traces:
                        t=json.loads(line)
                        name=t["image"]
                        old_case=base_match[name]
                        gt=old_case["gt"]
                        missed=set(np.flatnonzero(old_case["size"]=="small"))-old_case["hits"]
                        covered=sorted(missed & set(np.flatnonzero(coverage(gt,t["window"]))))
                        target=gt[covered]
                        raw=array(t["raw_source_clipped_xyxy"])
                        scores=np.asarray(t["decoded_xywh_score"])[:,4]
                        valid=np.asarray(t["raw_valid"])
                        a=RULES.iou(raw,target)
                        a[~valid]=0
                        crop=t["crop_nms_source"]
                        replay_ids=np.asarray(t["crop_nms_ids"],dtype=int)
                        if not np.allclose(raw[replay_ids],array(crop["bboxes"]),rtol=0,atol=.002):
                            count["coordinate_replay_mismatch_images"]+=1
                        unclipped=array(t["raw_crop_xyxy"])+np.tile(t["window"][:2],2)
                        before_clip=RULES.iou(unclipped,target)
                        crop_iou=RULES.iou(array(crop["bboxes"]),target)
                        crop_scores=np.asarray(crop["conf"])
                        final_record=alt_records[name]
                        final_iou=RULES.iou(array(final_record["boxes"]),target)
                        final_scores=np.asarray(final_record["scores"])
                        count.update(decoded=len(scores),below_floor=int((scores<=.001).sum()),
                                     invalid=int((~valid).sum()),after_crop_nms=len(crop_scores),
                                     after_combined_nms=len(final_scores),
                                     crop_nms_removed=len(t["confidence_pass_ids"])-len(crop_scores),
                                     merge_removed=len(crop_scores)+len(t["full_source"]["conf"])-len(final_scores),
                                     covered=len(covered),oracle_raw=oracle_count(a,scores),
                                     oracle_crop=oracle_count(crop_iou,crop_scores))
                        candidate_hist[0]+=np.histogram(scores,bins=np.linspace(0,1,11))[0]
                        if len(gt):
                            candidate_hist[1]+=np.histogram(RULES.iou(raw,gt).max(axis=1),bins=np.linspace(0,1,11))[0]
                        for j,index in enumerate(covered):
                            recovered=index in matches[name]["hits"]
                            label=stage(a[:,j],scores,crop_iou[:,j],crop_scores,final_iou[:,j],final_scores,recovered)
                            if label=="no_overlapping_candidate" and np.any((before_clip[:,j]>=.50)&(scores>=.25)):
                                label="clipping_loss"
                            count["any_overlap_below_export_floor"]+=bool(np.any((a[:,j]>=.50)&(scores<=.001)))
                            count[label]+=1
                            raw_hits=(a[:,j]>=.5)
                            count["raw_overlap_any"]+=bool(raw_hits.any())
                            count["raw_valid_025"]+=bool(np.any(raw_hits & (scores>=.25)))
                            writer.writerow([seed,policy,name,index,True,len(scores),float(a[:,j].max(initial=0)),
                                float(scores[raw_hits].max(initial=0)),bool(np.any(raw_hits & (scores<=.001))),
                                bool(np.any(raw_hits & (scores>=.25))),float(crop_iou[crop_scores>=.25,j].max(initial=0)),
                                float(final_iou[final_scores>=.25,j].max(initial=0)),label])
                            if label not in examples:
                                pn=f"{label}.jpg"
                                visualize(t,gt,index,seed,policy,out/pn)
                                examples[label]=pn
                        for index in sorted(missed-set(covered)):
                            writer.writerow([seed,policy,name,index,False,len(scores),"","","","","","","uncovered"])
                        count["uncovered"]+=len(missed)-len(covered)
                        alt=t["merged_050"]
                        final_record.update(boxes=alt["bboxes"],scores=alt["conf"])
                        premerge_records[name].update(
                            boxes=t["full_source"]["bboxes"]+crop["bboxes"],
                            scores=t["full_source"]["conf"]+crop["conf"])
                        merge_times.append(t["merge_replay_ms"])
                traced={r["image"] for r in records if "crop" in r}
                for name,case in base_match.items():
                    if name not in traced:
                        missed=set(np.flatnonzero(case["size"]=="small"))-case["hits"]
                        for index in sorted(missed):
                            writer.writerow([seed,policy,name,index,False,0,"","","","","","","no_crop"])
                        count["no_crop"]+=len(missed)
                if count["covered"]+count["uncovered"]+count["no_crop"]!=440:
                    raise ValueError("Miss accounting did not close")
                alt,_=score(OUT,list(alt_records.values()))
                premerge,_=score(OUT,list(premerge_records.values()))
                runs.append({"seed":seed,"policy":policy,"counts":dict(count),"native":native,
                             "alternative":alt,"original":scored,"premerge":premerge,
                             "median_merge_replay_ms_070_050":np.median(merge_times,axis=0).tolist(),
                             "p50_ms":float(np.median([r["end_to_end_ms"] for r in records])),
                             "p95_ms":float(np.quantile([r["end_to_end_ms"] for r in records],.95)),
                             "resources":read(run/"resources.json"),"confidence_iou_histograms":candidate_hist.tolist()})
    aggregate={}
    causes=("no_overlapping_candidate","below_operating_confidence","clipping_loss","crop_postprocessing_removed",
            "cross_merge_removed","matching_conflict","recovered")
    for policy in POLICIES:
        peers=[r for r in runs if r["policy"]==policy]
        sums=Counter()
        for r in peers:
            sums.update(r["counts"])
        values=[r["alternative"]["overall"]["recall_at_50"] for r in peers
                if r["alternative"]["overall"]["recall_at_50"] is not None]
        aggregate[policy]={"counts":dict(sums),"mean_p50_ms":mean(r["p50_ms"] for r in peers),
            "mean_p95_ms":mean(r["p95_ms"] for r in peers),
            "original_at_50":mean(r["original"]["overall"]["recall_at_50"] for r in peers),
            "alternative_at_50":mean(values) if values else None,"alternative_at_50_seeds":len(values),
            "alternative_small_tp_025":sum(r["alternative"]["small"]["tp_025"] for r in peers)}
    save(out/"summary.json",{"runs":runs,"aggregate":aggregate,"examples":examples,
         "oracle":"maximum one-to-one match among covered baseline misses, using raw or surviving crop candidates at score >=0.25"})
    fig,ax=plt.subplots(figsize=(10,4.7))
    positions=np.arange(len(POLICIES))
    bottom=np.zeros(len(positions))
    for key in causes:
        counts=[aggregate[p]["counts"].get(key,0) for p in POLICIES]
        ax.bar(positions,counts,bottom=bottom,label=key.replace("_"," "))
        bottom+=counts
    ax.set(ylabel="Covered baseline small misses",xticks=positions,xticklabels=POLICIES)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"failure_stages.png",dpi=165)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    OUT=parser.parse_args().output.resolve()
    report()

