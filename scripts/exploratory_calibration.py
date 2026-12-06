"""Run the approved image-disjoint ARMBench calibration study."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import yaml

from scripts.audit_saved_confidence import RULES, reliability, validate_membership
from scripts.four_seed_scale import PILOT, ROOT, SEEDS, SIZES
from scripts.targeted_crop_comparison import worker
from scripts.tiled_comparison import RESULTS, read, save, sha

STAGE = RESULTS / "armbench_pilot_staging_v1"
ROLES = ("fit", "threshold", "evaluation")
GROUPS = ("small", "medium", "large")
SPLIT_SEED = 20261206


def expit(values):
    return np.exp(-np.logaddexp(0, -values))


def logit(scores):
    return np.log(scores) - np.log1p(-scores)


def select(rows, prior):
    training = [row for row in rows if row["split"] == "train"]
    excluded_ids = {str(row["source_image_id"]) for row in training + prior}
    excluded_hashes = {row["image_sha256"] for row in training + prior}
    pool = [row for row in rows if row["split"] == "val"
            and str(row["source_image_id"]) not in excluded_ids
            and row["image_sha256"] not in excluded_hashes]
    sampled = random.Random(SPLIT_SEED).sample(sorted(pool, key=lambda row: row["image"]), 384)
    for key in ("source_image_id", "image_sha256"):
        if len({row[key] for row in sampled}) != len(sampled):
            raise ValueError(f"Selected images repeat {key}")
    return training, [row | {"role": ROLES[index // 128]} for index, row in enumerate(sampled)]


def dhash(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if image is None:
        raise ValueError(f"Cannot decode {path.name}")
    thumbnail = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(thumbnail[:, 1:] > thumbnail[:, :-1]).tobytes(), "big")


def prepare(out):
    prior = read(PILOT / "evaluation/manifest.json")
    training, manifest = select(read(STAGE / "file_manifest.json"), prior)
    signatures = []
    for row in [r | {"role": "train"} for r in training] + manifest:
        image = STAGE / row["image"]
        if sha(image) != row["image_sha256"]:
            raise ValueError(f"Image hash mismatch: {image.name}")
        signatures.append((row["role"], row["source_image_id"], dhash(image)))
    similar = [{"role_a": a[0], "id_a": a[1], "role_b": b[0], "id_b": b[1], "hamming": distance}
               for a, b in combinations(signatures, 2) if a[0] != b[0]
               and (distance := (a[2] ^ b[2]).bit_count()) <= 5]
    checkpoints = {}
    for seed in SEEDS:
        run = PILOT if seed == 0 else ROOT / f"seed_{seed}"
        for size, record in read(run / "evaluation/run_metadata.json")["seed_checkpoints"].items():
            if sha(RESULTS / record["root"] / record["path"]) != record["sha256"]:
                raise ValueError(f"Checkpoint mismatch: {seed}, {size}")
            checkpoints[f"s{seed}_{size}"] = record
    out.mkdir(parents=True)
    save(out / "manifest.json", manifest)
    save(out / "similarity_candidates.json", similar)
    save(out / "run_metadata.json", {
        "experiment_id": out.name, "seed_checkpoints": checkpoints, "split_seed": SPLIT_SEED,
        "manifest_sha256": sha(out / "manifest.json"), "source_manifest_sha256": sha(STAGE / "file_manifest.json"),
        "script_sha256": sha(Path(__file__)), "session_independence": "unknown", "official_test_used": False,
        "image_size": 320, "confidence_floor": .001, "nms_iou": .70, "max_det": 300,
        "dhash_cutoff": 5, "precision_target": .50, "size_offset_l2": .001,
    })
    (out / "inputs/images/val").mkdir(parents=True)
    (out / "inputs/labels/val").mkdir(parents=True)
    for row in manifest:
        image = Path(row["image"])
        label = Path("labels/val") / image.with_suffix(".txt").name
        if sha(STAGE / label) != row["label_sha256"]:
            raise ValueError(f"Label hash mismatch: {label.name}")
        for path in (image, label):
            shutil.copyfile(STAGE / path, out / "inputs" / path)
    (out / "development.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve() / "inputs"), "train": "images/val", "val": "images/val", "names": {0: "Object"}}))


def fit(scores, truth, sizes, stratified):
    features = np.column_stack((logit(np.clip(scores, 1e-6, 1 - 1e-6)), np.ones(len(scores))))
    if stratified:
        features = np.column_stack((features, sizes == "small", sizes == "large"))
    if len(set(truth)) != 2:
        raise ValueError("Fitting needs both positive and negative detections")

    def objective(parameters):
        prediction = features @ parameters
        return np.mean(np.logaddexp(0, prediction) - truth * prediction) + .001 * np.sum(parameters[2:] ** 2)

    parameters = np.array([1., 0.] + ([0., 0.] if stratified else []))
    penalty = np.array([0., 0.] + ([.002, .002] if stratified else []))
    for _ in range(100):
        probabilities = expit(features @ parameters)
        gradient = features.T @ (probabilities - truth) / len(scores) + penalty * parameters
        if np.max(np.abs(gradient)) < 1e-8:
            if parameters[0] <= 0:
                raise ValueError("The fitted slope is not positive")
            return parameters.tolist()
        weights = probabilities * (1 - probabilities)
        hessian = (features.T * weights) @ features / len(scores) + np.diag(penalty)
        delta = np.linalg.solve(hessian, gradient)
        loss = objective(parameters)
        for step in .5 ** np.arange(25):
            candidate = parameters - step * delta
            if objective(candidate) < loss:
                parameters = candidate
                break
        else:
            raise RuntimeError("Calibration line search did not converge")
    raise RuntimeError("Calibration optimizer did not converge")


def threshold(scores, hits):
    order = np.argsort(-scores, kind="stable")
    scores, hits = scores[order], hits[order]
    total = np.cumsum(hits)
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True]) if len(scores) else []
    feasible = [index for index in ends if total[index] / (index + 1) >= .50]
    if not feasible:
        return None
    return float(scores[max(feasible, key=lambda index: (total[index], -index))])


def score_role(items, parameters=None):
    scores, hits, sizes, true_small = [], [], [], []
    targets = {size: 0 for size in GROUPS}
    for row, gt in items:
        shape = row["height_width"]
        target_sizes = RULES.sizes(gt, shape)
        for size in target_sizes:
            targets[size] += 1
        predicted = RULES.sizes(np.asarray(row["boxes"]).reshape(-1, 4), shape)
        confidence = np.asarray(row["scores"])
        if parameters is not None:
            linear = parameters[0] * logit(np.clip(confidence, 1e-6, 1 - 1e-6)) + parameters[1]
            if len(parameters) == 4:
                linear += parameters[2] * (predicted == "small") + parameters[3] * (predicted == "large")
            confidence = expit(linear)
        boxes, values, decisions = RULES.classify(row | {"scores": confidence.tolist()}, gt)
        scores.extend(values)
        sizes.extend(RULES.sizes(boxes, shape))
        hits.extend(target is not None for target, _ in decisions)
        true_small.extend(target is not None and target_sizes[target] == "small" for target, _ in decisions)
    return np.asarray(scores), np.asarray(hits), np.asarray(sizes), np.asarray(true_small), targets


def analyze(out, tag):
    manifest = read(out / "manifest.json")
    roles = {Path(row["image"]).name: row["role"] for row in manifest}
    records = [json.loads(line) for line in (out / tag / "predictions.jsonl").read_text().splitlines()]
    validate_membership(records, manifest)
    items = {role: [] for role in ROLES}
    for row in records:
        gt = RULES.targets(out / "inputs/labels/val" / Path(row["image"]).with_suffix(".txt").name, row["height_width"])
        items[roles[row["image"]]].append((row, gt))
    fit_scores, fit_hits, fit_sizes, _, fit_targets = score_role(items["fit"])
    methods = {"raw": None, "global": fit(fit_scores, fit_hits, fit_sizes, False),
               "size_conditioned": fit(fit_scores, fit_hits, fit_sizes, True)}
    support = {size: {"predictions": int((fit_sizes == size).sum()),
                      "tp": int((fit_hits & (fit_sizes == size)).sum())} for size in GROUPS}
    result = {"fit_targets": fit_targets, "fit_support": support, "methods": {}}
    for name, parameters in methods.items():
        selection_scores, selection_hits, _, _, selection_targets = score_role(items["threshold"], parameters)
        cutoff = threshold(selection_scores, selection_hits)
        scores, hits, _, small, targets = score_role(items["evaluation"], parameters)
        kept = scores >= cutoff if cutoff is not None else np.zeros(len(scores), dtype=bool)
        count, tp = int(kept.sum()), int((hits & kept).sum())
        small_tp = int((small & kept).sum())
        result["methods"][name] = {"parameters": parameters, "threshold": cutoff,
            "threshold_targets": selection_targets, "evaluation_targets": targets, "accepted": count,
            "tp": tp, "fp": count - tp, "fn": sum(targets.values()) - tp,
            "precision": tp / count if count else None, "recall": tp / sum(targets.values()),
            "small_tp": small_tp, "small_recall": small_tp / targets["small"],
            "reliability": reliability(scores, hits)}
    save(out / tag / "calibration.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        worker(out, args.worker, "full320", run_name=args.worker)
        analyze(out, args.worker)
        return
    if not out.exists():
        prepare(out)
    if args.prepare_only:
        return
    for tag in read(out / "run_metadata.json")["seed_checkpoints"]:
        if (out / tag / "calibration.json").exists():
            continue
        if (out / tag).exists():
            from scripts.four_seed_scale import preserve
            preserve(out / tag)
        subprocess.run([sys.executable, "-m", "scripts.exploratory_calibration", str(out), "--worker", tag], check=True)


if __name__ == "__main__":
    main()
