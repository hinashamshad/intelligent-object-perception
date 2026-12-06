"""Summarize only complete, matched scale-aware seed pairs."""
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.four_seed_scale import PILOT, ROOT, SEEDS, SIZES
from scripts.tiled_comparison import read, save, sha


def collect():
    rows=[]
    for seed in SEEDS:
        folder=PILOT if seed==0 else ROOT/f"seed_{seed}"
        analysis=folder/"evaluation/analysis"
        if not (analysis/"comparison.json").exists():
            continue
        meta=read(folder/"evaluation/run_metadata.json")
        assert meta["actual_seed"]==seed and meta["inference_size"]==320
        assert sha(folder/"evaluation/manifest.json")==sha(PILOT/"evaluation/manifest.json")
        arms=read(analysis/"comparison.json")["arms"]
        with (analysis/"per_target.csv").open(newline="") as f:
            small_scores={str(size):[] for size in SIZES}
            for row in csv.DictReader(f):
                if row["size"]=="small" and float(row["best_raw_iou"])>=.50:
                    small_scores[row["train_size"]].append(float(row["best_score_at_iou50"]))
        for size in SIZES:
            arm=arms[str(size)]
            info=arm["final"]
            small=arm["decomposition"]["small"]
            res=read(folder/f"train{size}/training_resources.json")
            assert res["completed"]
            settings=read(folder/f"train{size}/training_configuration.json")
            expected=read(PILOT/f"train{size}/training_configuration.json")
            excluded={"seed","data","project"}
            assert settings["seed"]==seed and settings["imgsz"]==size
            assert all(settings[k]==v for k,v in expected.items() if k not in excluded)
            checkpoint=read(folder/f"train{size}/checkpoints.json")["12"]
            assert sha(folder/f"train{size}"/checkpoint["path"])==checkpoint["sha256"]
            assert small["targets"]==440 and info["overall"]["targets"]==1375
            times=res.get("trainer_validation_seconds")
            rows.append({
                "seed":seed,"train_px":size,"recall_at_50":info["overall"]["recall_at_50"],
                "map50_95":arm["native"]["metrics/mAP50-95(B)"],"overall_tp":info["overall"]["tp_025"],
                "overall_fp":info["overall"]["fp_025"],"small_targets":small["targets"],
                "small_iou50":small["raw_matching_iou"],
                "small_raw_below_025":small["raw_matching_iou"]-small["score_eligible"],
                "small_localized_median_confidence":median(small_scores[str(size)]) if small_scores[str(size)] else None,
                "small_at_50_count":None if info["small"]["recall_at_50"] is None else
                    round(info["small"]["recall_at_50"]*small["targets"]),
                "small_tp":small["recovered"],"small_fp":info["small"]["fp_025"],
                "small_recall_025":info["small"]["recall_025"],
                "wall_seconds":res["wall_seconds"],"validation_seconds":sum(times) if times is not None else None,
                "wall_excluding_validation_seconds":res["wall_seconds"]-sum(times) if times is not None else None,
                "peak_training_rss_mib":res["peak_process_rss_bytes"]/2**20 if res.get("peak_process_rss_bytes") else None,
                "inference_p50_ms":arm["p50_ms"],"inference_p95_ms":arm["p95_ms"],
            })
    return rows


def stats(values):
    return {"mean":mean(values) if values else None,"sd":stdev(values) if len(values)>1 else None,
            "n":len(values),"values":values}


def aggregate(rows):
    grouped={(r["seed"],r["train_px"]):r for r in rows}
    complete=sorted({s for s,_ in grouped if (s,320) in grouped and (s,480) in grouped})
    result={}
    for key in rows[0].keys()-{"seed","train_px"}:
        matched=[(grouped[s,320][key],grouped[s,480][key]) for s in complete]
        deltas=[b-a for a,b in matched if a is not None and b is not None]
        result[key]={"320":stats([a for a,b in matched if a is not None and b is not None]),
                     "480":stats([b for a,b in matched if a is not None and b is not None]),
                     "delta":stats(deltas)}
    return complete,result


def write_documents(out, complete, summary):
    report = Path("documentation/four_seed_validation_results.md")
    relative = "../" + out.relative_to(Path.cwd()).as_posix()
    results = (out / "results.md").read_text(encoding="utf-8")
    events = [json.loads(line) for line in (ROOT / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    failures = [event for event in events if isinstance(event["status"], dict)
                and event["status"].get("exit_code", 0) != 0]
    attempt_summary = "\n".join(
        f"- Seed {event['seed']}, phase {event['phase']}, exit {event['status']['exit_code']} at {event['time']}."
        for event in failures
    )
    example_links = []
    for seed in complete:
        run = PILOT if seed == 0 else ROOT / f"seed_{seed}"
        examples = (run / "evaluation/analysis/example_predictions").relative_to(Path.cwd())
        example_links.append(f"[Seed {seed} examples](../{examples.as_posix()})")
    report.write_text(
        results + "\nEach pair used YOLO26n, the same pretrained weights, 128 training images, "
        "12 CPU epochs, and 320 px scoring. Training resolution was the intervention. "
        "Primary trainer validation used 6,650 development images; the paired comparison "
        "used the same 128 development frames for every arm. The official test split stayed closed. "
        "Recording-session independence remains unknown.\n\n"
        f"[Per-seed table]({relative}/per_seed.csv) · [Paired comparison]({relative}/paired_comparison.png) "
        f"· [Paired differences]({relative}/paired_differences.png) · "
        f"[Machine-readable statistics]({relative}/comparison.json)\n\n"
        + " · ".join(example_links)
        + (f"\n\n## Interrupted attempts\n\n{attempt_summary}\n" if failures else "\n"),
        encoding="utf-8",
    )
    lines = ["# Research interpretation", "",
             f"Scored seed pairs: {len(complete)}/4 ({', '.join(map(str, complete))}).", ""]
    for field, label in (
        ("recall_at_50", "Overall recall at ≥50% precision"),
        ("map50_95", "Box mAP@50–95"),
        ("small_iou50", "Small targets with a raw box at IoU ≥0.50"),
        ("small_localized_median_confidence", "Median raw confidence conditional on small-target localization"),
        ("small_raw_below_025", "Localized small targets with all matching scores below 0.25"),
        ("small_at_50_count", "Small targets detected at ≥50% precision"),
        ("small_tp", "Small true positives at confidence 0.25"),
        ("wall_seconds", "Training and validation time in seconds"),
    ):
        deltas = summary[field]["delta"]["values"]
        values = ", ".join(f"{value:+.4g}" for value in deltas) or "no defined paired values"
        lines.append(f"- {label}, paired 480–320 differences: {values}.")
    overall = summary["recall_at_50"]["delta"]["values"]
    small = summary["small_tp"]["delta"]["values"]
    if len(complete) < 4 or len(overall) < 4:
        outcome = "D — Inconclusive"
    elif all(x > 0 for x in overall) and all(x > 0 for x in small):
        outcome = "A — Consistent improvement at both operational endpoints"
    elif any(x > 0 for x in overall + small):
        outcome = "B — Mixed improvement across seeds or operational endpoints"
    else:
        outcome = "C — No improvement reproduced at the operational endpoints"
    lines += ["", f"**Outcome {outcome}.**",
              "", "The listed recall and mAP differences are fractions. Raw matches measure localization "
              "before confidence filtering. The 0.25 counts show how much localization survives the "
              "operating threshold. Judge the extra CPU cost against the operational counts and the "
              "paired time differences. The fixed development split and unknown capture grouping "
              "limit conclusions about independent scenes, clutter and occlusion.",
              "", "A follow-up could measure size-stratified confidence and calibration on separate "
              "development partitions and assess whether re-observation recovers low-confidence targets. "
              "No follow-up experiment was launched.", ""]
    Path("documentation/research_interpretation.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    rows=collect()
    complete,summary=aggregate(rows)
    out=ROOT/("aggregate" if len(complete)==4 else f"partial_{len(complete)}_seed_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir()
    save(out/"comparison.json",{"complete_seeds":complete,"rows":rows,"matched_statistics":summary,
        "statistical_unit":"one matched training seed, fixed development images","official_test_used":False})
    with (out/"per_seed.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    grouped={(r["seed"],r["train_px"]):r for r in rows}
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,(key,label) in zip(axes.flat,(
        ("recall_at_50","Overall recall at ≥50% precision"),("map50_95","Box mAP@50–95"),
        ("small_iou50","Small raw boxes at IoU ≥0.50"),("small_at_50_count","Small matches at ≥50% precision"),
        ("small_tp","Small matches at confidence 0.25"),("wall_seconds","Train and validation wall time (s)"),
    )):
        for seed in complete:
            ax.plot(SIZES,[grouped[seed,s][key] for s in SIZES],marker="o",label=f"seed {seed}")
        ax.set(title=label,xticks=SIZES,xlabel="Training size (px)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"paired_comparison.png",dpi=165)
    fig,ax=plt.subplots(figsize=(7,4))
    for i,(key,name) in enumerate((("recall_at_50","Recall at ≥50% precision"),("map50_95","mAP@50–95"))):
        ax.bar([seed+.35*i for seed in complete],
               [(grouped[seed,480][key]-grouped[seed,320][key])*100 for seed in complete],width=.35,label=name)
    ax.axhline(0,color="gray")
    ax.set(xticks=[seed+.175 for seed in complete],xticklabels=complete,
           xlabel="Seed",ylabel="480 minus 320 (percentage points)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"paired_differences.png",dpi=165)
    with (out/"results.md").open("x",encoding="utf-8") as f:
        f.write(f"# Matched scale-aware training results\n\nComplete seed pairs: {complete}. All use the same 128 development frames.\n\n")
        f.write("| Seed | Training size | Overall recall at ≥50% precision | Box mAP@50–95 | Raw small matches | Small matches at ≥50% precision | Small TP at 0.25 | Overall TP/FP | Train + validation seconds |\n"
                "|---|---:|---:|---:|---:|---:|---:|---|---:|\n")
        def fmt(value, as_percent=False):
            return "unreached" if value is None else f"{value:.2%}" if as_percent else f"{value:.4g}"
        for r in rows:
            f.write(f"| {r['seed']} | {r['train_px']} | {fmt(r['recall_at_50'],True)} | {fmt(r['map50_95'],True)} | "
                    f"{r['small_iou50']}/440 | {fmt(r['small_at_50_count'])} | {r['small_tp']} | "
                    f"{r['overall_tp']}/{r['overall_fp']} | {r['wall_seconds']:.1f} |\n")
        f.write("\n| Metric | Paired n | 320 mean ± SD | 480 mean ± SD | 480–320 mean ± SD |\n|---|---:|---|---|---|\n")
        for key,data in sorted(summary.items()):
            fields=[]
            for label in ("320","480","delta"):
                x=data[label]
                fields.append("—" if x["mean"] is None else f"{x['mean']:.5g}" +
                              (f" ± {x['sd']:.5g}" if x["sd"] is not None else ""))
            f.write(f"| {key} | {data['delta']['n']} | " + " | ".join(fields) + " |\n")
        f.write("\nUndefined operating points are excluded pairwise. One fixed development split and a small seed count support descriptive variability. No significance claim is made.\n")
    write_documents(out, complete, summary)
    return out


if __name__=="__main__":
    main()

