"""Read-only label, duplicate and scene-similarity audit of the derived dataset."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def panel(image, labels, title, selected=None):
    canvas = cv2.resize(image, (480, 400))
    cv2.rectangle(canvas, (0, 0), (480, 27), (20, 20, 20), -1)
    cv2.putText(canvas, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
    h, w = image.shape[:2]
    for index, item in enumerate(labels):
        if selected is not None and index not in selected:
            continue
        color = ((70, 230, 70), (40, 170, 255), (255, 170, 40))[index % 3]
        x, y, bw, bh = item["bbox"]
        a, b = round(x * 480 / w), round(y * 400 / h)
        cv2.rectangle(canvas, (a, b), (round((x+bw)*480/w), round((y+bh)*400/h)), color, 1)
        for polygon in item["segmentation"]:
            points = np.asarray(polygon).reshape(-1, 2) * [480/w, 400/h]
            cv2.polylines(canvas, [np.rint(points).astype(np.int32)], True, color, 1)
        cv2.putText(canvas, f"Object {item['id']}", (a, max(33, b-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
    return canvas


def digest_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def save_panels(output, name, panels):
    for start in range(0, len(panels), 6):
        items = panels[start:start + 6]
        if len(items) % 2:
            items = [*items, np.zeros_like(items[0])]
        sheet = np.vstack([np.hstack(items[i:i+2]) for i in range(0, len(items), 2)])
        if not cv2.imwrite(str(output / f"{name}_{start // 6 + 1:02d}.jpg"), sheet):
            raise OSError("Could not write audit preview")


def audit(root, output):
    exact = defaultdict(list)
    fingerprints = {}
    duplicate_panels, examples, duplicates = [], [], []
    results = {}
    for split in ("train", "val"):
        counts = Counter()
        images = sorted((root / "images" / split).glob("*.jpg"))
        label_root = root / "labels" / split
        labels_on_disk = {p.stem for p in label_root.glob("*.txt")}
        counts.update(images=len(images), label_files=len(labels_on_disk),
                      unexpected_label_files=len(labels_on_disk - {p.stem for p in images}))
        hashes, names, density = [], [], []
        for file in images:
            path = label_root / (file.stem + ".txt")
            if not path.is_file():
                counts["missing_labels"] += 1
                continue
            source = json.loads((root / "original_polygons" / split / f"{file.stem}.json").read_text())
            targets = source["annotations"]
            rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
            boxes = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
            if len(targets) != len(boxes):
                raise ValueError(f"Source and derived row counts differ: {file}")
            counts["objects"] += len(boxes)
            counts["empty_labels"] += not len(boxes)
            counts["invalid_boxes"] += int(np.sum(
                ~np.isfinite(boxes).all(axis=1) | (boxes[:, 3:] <= 0).any(axis=1)))
            counts["unexpected_classes"] += int(np.count_nonzero(boxes[:, 0] != 0))
            lo, hi = boxes[:, 1:3] - boxes[:, 3:5] / 2, boxes[:, 1:3] + boxes[:, 3:5] / 2
            counts["outside_boxes"] += int(np.sum(((lo < -1e-6) | (hi > 1+1e-6)).any(axis=1)))
            intersect = np.minimum(hi[:, None], hi) - np.maximum(lo[:, None], lo)
            overlap = int(np.triu((intersect > 0).all(axis=2), 1).sum())
            counts["images_with_box_overlap"] += bool(overlap)
            density.append((len(boxes), overlap, file.stem, source["image"]["file_name"]))
            grouped = defaultdict(list)
            for index, box in enumerate(boxes):
                grouped[tuple(box)].append(index)
            data = file.read_bytes()
            exact[hashlib.sha256(data).hexdigest()].append((split, file.name))
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                counts["unreadable"] += 1
                continue
            hashes.append(digest_image(image))
            names.append(file.name)
            for indexes in grouped.values():
                if len(indexes) < 2:
                    continue
                instances = [targets[index] for index in indexes]
                geometry = [json.dumps(item["segmentation"], separators=(",", ":"))
                            for item in instances]
                masks = []
                for item in instances:
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    for p in item["segmentation"]:
                        cv2.fillPoly(mask, [np.rint(p).astype(np.int32).reshape(-1, 2)], 1)
                    masks.append(mask)
                same = all(np.array_equal(masks[0], mask) for mask in masks[1:])
                duplicates.append({
                    "split": split, "file": file.name, "source": source["image"]["file_name"],
                    "annotation_ids": [item["id"] for item in instances], "rows_suppressed": len(indexes)-1,
                    "identical_polygon_lists": len(set(geometry)) == 1,
                    "identical_raster_masks": same,
                    "mask_iou_against_first": [float(np.count_nonzero(masks[0] & mask) /
                                                    max(1, np.count_nonzero(masks[0] | mask)))
                                               for mask in masks[1:]],
                })
                counts["duplicate_rows"] += len(indexes) - 1
                duplicate_panels.append(panel(image, targets, f"{split} / {file.name}", indexes))
        fingerprints[split] = (names, np.asarray(hashes))
        positive = sorted(item for item in density if item[0])
        median = np.median([r[0] for r in positive])
        typical = min(positive, key=lambda item: abs(item[0] - median))
        for kind, row in (("typical", typical), ("clutter", max(density)),
                          ("overlap", max(density, key=lambda item: item[1]))):
            _, _, stem, _ = row
            image = cv2.imread(str(root / "images" / split / (stem + ".jpg")))
            annotations = json.loads((root / "original_polygons" / split / f"{stem}.json").read_text())
            examples.append(panel(image, annotations["annotations"], f"{split} / {kind} / {stem}"))
        results[split] = {"counts": dict(counts), "object_count_p95": float(np.percentile(
            [r[0] for r in density], 95)), "densest": sorted(density, reverse=True)[:5],
            "most_overlap": sorted(density, key=lambda item: item[1], reverse=True)[:5]}
        print(f"Audited {split}: {counts['images']} images", flush=True)
    train_names, train = fingerprints["train"]
    val_names, val = fingerprints["val"]
    nearest, close = [], []
    for name, fingerprint in zip(train_names, train, strict=True):
        distances = np.count_nonzero(val != fingerprint, axis=1)
        index = int(distances.argmin())
        nearest.append([name, val_names[index], int(distances[index])])
        close.extend([name, val_names[i], int(distances[i])] for i in np.flatnonzero(distances <= 5))
    nearest.sort(key=lambda row: row[2])
    close.sort(key=lambda row: row[2])
    comparisons = []
    for a, b, distance in (close or nearest)[:6]:
        for split, name in (("train", a), ("val", b)):
            im = cv2.imread(str(root / "images" / split / name))
            comparisons.append(panel(im, [], f"{split} / {name} / dHash distance {distance}"))
    save_panels(output, "nearest_scene_pairs", comparisons)
    save_panels(output, "duplicate_boxes", duplicate_panels)
    save_panels(output, "representative", examples)
    return {
        "splits": results, "duplicate_box_groups": duplicates,
        "exact_duplicate_images": [group for group in exact.values() if len(group) > 1],
        "dhash_pairs_at_most_5_bits": close, "nearest_for_each_training_image": nearest,
        "has_test_directory": (root / "images" / "test").is_dir(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audit.json").write_text(
        json.dumps(audit(args.source, args.output), indent=2), encoding="utf-8"
    )
