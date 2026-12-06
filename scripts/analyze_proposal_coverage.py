"""Recompute matched precision and partition small-object misses by crop coverage."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.analyze_targeted_crops import score, draw
from scripts.proposal_coverage import OUT, SOURCE
from scripts.tiled_comparison import read, save

POLICIES=("full320","targeted","fixed_center","gradient_grid")


def coverage(gt, crop):
    if crop is None:
        return np.zeros(len(gt),dtype=bool)
    bounds=np.asarray(crop)
    intersection=np.maximum(0,np.minimum(gt[:,2:],bounds[2:])-np.maximum(gt[:,:2],bounds[:2])).prod(axis=1)
    area=(gt[:,2:]-gt[:,:2]).prod(axis=1)
    return intersection >= .90*area


def report():
    rows, cases, examples = [], [], {}
    (OUT/"example_predictions").mkdir()
    prior=read(SOURCE/"comparison.json")["per_seed"]
    for seed in map(str,range(4)):
        all_matches={}
        for policy in POLICIES:
            source=(SOURCE if policy in ("full320","targeted") else OUT)/f"s{seed}_{policy}"
            with (source/"predictions.jsonl").open() as f:
                records=[json.loads(line) for line in f]
            stats, matches=score(OUT,records)
            all_matches[policy]=matches
            if len(records)!=128 or set(matches)!=set(all_matches["full320"]) or stats["small"]["targets"]!=440:
                raise ValueError("Sample or label denominator differs")
            if policy in ("full320","targeted"):
                expected=next(r["overall_recall_at_50"] for r in prior if r["seed"]==seed and r["arm"]==policy)
                if stats["overall"]["recall_at_50"] != expected:
                    raise ValueError("Earlier reported result did not reproduce")
            native=read(source/"metrics.json")
            p,r=(native[f"metrics/{k}(B)"] for k in ("precision","recall"))
            latencies=[r["end_to_end_ms"] for r in records]
            row={"seed":seed,"policy":policy,"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0,
                 "map50":native["metrics/mAP50(B)"],"map50_95":native["metrics/mAP50-95(B)"],
                 "overall_at_50":stats["overall"]["recall_at_50"],"small_at_50":stats["small"]["recall_at_50"],
                 "small_tp_025":stats["small"]["tp_025"],"fp_025":stats["overall"]["fp_025"],
                 "duplicates":sum(d["duplicates"] for d in matches.values()),
                 "median_ms":float(np.median(latencies)),"p95_ms":float(np.quantile(latencies,.95)),
                 "crops":sum(record.get("crop") is not None for record in records),
                 "missed_small_base":0,"uncovered":0,"covered_still_missed":0,"covered_recovered":0,
                 "uncovered_recovered":0}
            for name,case in matches.items():
                old=all_matches["full320"][name]
                missed=set(np.flatnonzero(old["size"]=="small"))-old["hits"]
                covered=missed & set(np.flatnonzero(coverage(old["gt"],case["crop"])))
                recovered=missed & case["hits"]
                parts={"missed_small_base":len(missed),"uncovered":len(missed-covered-recovered),
                       "covered_still_missed":len(covered-recovered),"covered_recovered":len(covered&recovered),
                       "uncovered_recovered":len(recovered-covered)}
                for key,value in parts.items():
                    row[key]+=value
                cases.append({"seed":seed,"policy":policy,"image":name,"coverage_ids":sorted(map(int,covered)),
                              "recovered_ids":sorted(map(int,recovered)),**parts})
                if policy in ("fixed_center","gradient_grid") and covered-recovered and policy not in examples:
                    file=policy+"_covered_miss.jpg"
                    draw(OUT,name,{"full320":old,policy:case},[min(covered-recovered)],file)
                    examples[policy]=file
            rows.append(row)
    with (OUT/"metrics.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    with (OUT/"per_image.jsonl").open("x") as f:
        for row in cases:
            f.write(json.dumps(row)+"\n")
    aggregate={}
    for policy in POLICIES:
        data=[r for r in rows if r["policy"]==policy]
        aggregate[policy]={}
        for key in data[0]:
            if key in ("seed","policy"):
                continue
            values=[r[key] for r in data if r[key] is not None]
            aggregate[policy][key]={"n":len(values),"mean":float(np.mean(values)) if values else None,
                                    "sd":float(np.std(values,ddof=1)) if len(values)>1 else None}
        aggregate[policy]["budget_passes"]=sum(r["p95_ms"]<=4*rows[4*int(r["seed"])]["p95_ms"] and
            r["median_ms"]<=4*rows[4*int(r["seed"])]["median_ms"] for r in data)
    save(OUT/"comparison.json",{"aggregate":aggregate,"rows":rows,"examples":examples})
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for policy in POLICIES:
        data=[r for r in rows if r["policy"]==policy]
        axes[0].plot(range(4),[r["overall_at_50"] for r in data],marker="o",label=policy)
        axes[1].plot(range(4),[(r["covered_still_missed"]+r["covered_recovered"])/r["missed_small_base"]
                              for r in data],marker="o",label=policy)
    for ax,title in zip(axes,("Overall recall at ≥50% precision","Crop coverage of baseline small misses")):
        ax.set(title=title,xlabel="Checkpoint seed",ylabel="Fraction",xticks=range(4))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/"coverage_comparison.png",dpi=160)


if __name__=="__main__":
    report()

