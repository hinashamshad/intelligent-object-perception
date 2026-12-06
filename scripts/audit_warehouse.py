"""Audit the original COCO splits and visualize their ground-truth annotations."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from scripts.train import valid_geometry


def issue(issues, kind, example):
    entry = issues.setdefault(kind, {"count": 0, "examples": []})
    entry["count"] += 1
    if len(entry["examples"]) < 10:
        entry["examples"].append(example)


def read_image(path):
    data = path.read_bytes()
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR), data


def rle_counts(value):
    """Decode COCO's signed, delta-coded run lengths or accept plain counts."""
    if isinstance(value, list):
        if any(type(count) is not int or count < 0 for count in value):
            raise ValueError("Invalid uncompressed run length")
        return value
    if not isinstance(value, str):
        raise TypeError("Expected COCO RLE counts")
    counts = []
    cursor = 0
    while cursor < len(value):
        count = 0
        shift = 0
        while True:
            if cursor >= len(value) or shift > 60:
                raise ValueError("Truncated or oversized RLE count")
            code = ord(value[cursor]) - 48
            cursor += 1
            if not 0 <= code <= 63:
                raise ValueError("Invalid compressed RLE character")
            count |= (code & 31) << shift
            shift += 5
            if not code & 32:
                if code & 16:
                    count -= 1 << shift
                break
        if len(counts) > 2:
            count += counts[-2]
        if count < 0:
            raise ValueError("Negative RLE count")
        counts.append(count)
    return counts


def validate_rle(segmentation, height, width):
    counts = rle_counts(segmentation["counts"])
    if segmentation.get("size") != [height, width] or sum(counts) != height * width:
        raise ValueError("RLE dimensions or total length do not match image")
    if not sum(counts[1::2]):
        raise ValueError("RLE mask is empty")
    return counts


def inspect_split(root, split, annotation_file, output, seen, sample_count):
    dataset = json.loads(annotation_file.read_text(encoding="utf-8-sig"))
    images = {}
    issues = {}
    for record in dataset["images"]:
        if record["id"] in images:
            issue(issues, "duplicate_image_id", str(record["id"]))
        images[record["id"]] = record
    categories = {entry["id"]: entry["name"] for entry in dataset.get("categories", [])}
    annotations = defaultdict(list)
    counts = Counter()
    annotation_ids = set()
    for annotation in dataset["annotations"]:
        image_id = annotation["image_id"]
        if image_id not in images:
            issue(issues, "orphan_annotation", str(annotation.get("id")))
            continue
        annotations[image_id].append(annotation)
        annotation_id = annotation.get("id")
        if annotation_id is None or annotation_id in annotation_ids:
            issue(issues, "missing_or_duplicate_annotation_id", str(annotation_id))
        annotation_ids.add(annotation_id)
        category = annotation.get("category_id")
        if category not in categories:
            issue(issues, "unknown_category", str(category))
        counts[categories.get(category, str(category))] += 1

    dimensions = Counter()
    formats = Counter()
    mask_formats = Counter()
    areas = []
    overlap_pairs = 0
    images_with_box_overlap = 0
    occlusion_values = Counter()
    sample_files = []
    samples = 0
    for image_id, record in sorted(images.items(), key=lambda pair: str(pair[0])):
        name = record["file_name"]
        source = (root / name).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            issue(issues, "missing_or_outside_root", name)
            continue
        pixels, data = read_image(source)
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            previous_split, previous_name = seen[digest]
            label = "cross_split_duplicate" if previous_split != split else "within_split_duplicate"
            issue(issues, label, f"{previous_split}/{previous_name} → {split}/{name}")
        else:
            seen[digest] = (split, name)
        if pixels is None:
            issue(issues, "unreadable_image", name)
            continue
        height, width = pixels.shape[:2]
        dimensions[f"{width}x{height}"] += 1
        formats[source.suffix.lower()] += 1
        if (width, height) != (record.get("width"), record.get("height")):
            issue(issues, "dimension_mismatch", name)
        if not annotations[image_id]:
            issue(issues, "empty_annotation", name)
        draw = samples < sample_count and bool(annotations[image_id])
        boxes = []
        if draw:
            original = output / f"{split}_{samples + 1:02d}_original.jpg"
            original = original.with_suffix(source.suffix.lower())
            original.write_bytes(data)
        for annotation in annotations[image_id]:
            if "occluded" in annotation:
                occlusion_values[str(annotation["occluded"])] += 1
            box = annotation.get("bbox", [])
            bbox_valid = False
            if isinstance(box, list) and len(box) == 4 and all(
                isinstance(value, (float, int)) and math.isfinite(value) for value in box
            ):
                x, y, w, h = box
                bbox_valid = (
                    w > 0 and h > 0 and min(x, y) >= -1e-3
                    and x + w <= width + 1e-3 and y + h <= height + 1e-3
                )
            if not bbox_valid:
                issue(issues, "invalid_box", f"{name}: {annotation.get('id')}")
            else:
                boxes.append((x, y, x + w, y + h))
                areas.append(w * h)
            segmentation = annotation.get("segmentation")
            kind = "missing_or_other"
            if isinstance(segmentation, list) and segmentation:
                kind = "polygon"
                for flat in segmentation:
                    polygon = np.asarray(flat, dtype=float)
                    scaled = polygon / np.resize([width, height], polygon.shape)
                    if not valid_geometry((0, *scaled), "segment"):
                        issue(issues, "invalid_polygon", f"{name}: {annotation.get('id')}")
                    elif draw:
                        cv2.polylines(
                            pixels, [np.rint(polygon).astype(np.int32).reshape(-1, 2)],
                            True, (0, 220, 255), 2,
                        )
            elif isinstance(segmentation, dict) and "counts" in segmentation:
                kind = "rle"
                try:
                    runs = validate_rle(segmentation, height, width)
                except (TypeError, ValueError):
                    issue(issues, "invalid_rle", f"{name}: {annotation.get('id')}")
                else:
                    if draw:
                        mask = np.empty(height * width, dtype=np.uint8)
                        offset = 0
                        for index, length in enumerate(runs):
                            mask[offset:offset + length] = index % 2
                            offset += length
                        contours, _ = cv2.findContours(
                            mask.reshape((height, width), order="F"),
                            cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE,
                        )
                        cv2.drawContours(pixels, contours, -1, (0, 220, 255), 2)
            mask_formats[kind] += 1
            if draw and bbox_valid:
                cv2.rectangle(pixels, (round(x), round(y)), (round(x+w), round(y+h)),
                              (75, 230, 75), 2)
                category_id = annotation.get("category_id")
                label = categories.get(category_id, str(category_id) if category_id is not None else "")
                object_id = annotation.get("id")
                if object_id is not None:
                    label = f"{label} #{object_id}".strip()
                if label:
                    cv2.putText(pixels, label, (max(0, round(x)), max(18, round(y) - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (75, 230, 75), 2)
        intersecting = sum(
            min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)
            for index, (ax1, ay1, ax2, ay2) in enumerate(boxes)
            for bx1, by1, bx2, by2 in boxes[index + 1:]
        )
        overlap_pairs += intersecting
        images_with_box_overlap += bool(intersecting)
        if draw:
            target = output / f"{split}_{samples + 1:02d}.jpg"
            if not cv2.imwrite(str(target), pixels):
                raise OSError(f"Could not save {target}")
            samples += 1
            sample_files.append({"image": name, "original": original.name, "overlay": target.name})
    return {
        "annotation_file": str(annotation_file),
        "declared_images": len(dataset["images"]),
        "decoded_images": sum(formats.values()),
        "declared_annotations": len(dataset["annotations"]),
        "image_formats": dict(formats),
        "image_dimensions": dict(dimensions),
        "categories": categories,
        "annotations_per_category": dict(counts),
        "mask_formats": dict(mask_formats),
        "objects_per_declared_image": dict(sorted(
            Counter(len(annotations[image_id]) for image_id in images).items()
        )),
        "box_area_pixels_squared": {
            "valid_count": len(areas),
            "min": min(areas) if areas else None,
            "median": float(np.median(areas)) if areas else None,
            "max": max(areas) if areas else None,
        },
        "box_overlap_pairs": overlap_pairs,
        "images_with_box_overlap": images_with_box_overlap,
        "explicit_occlusion_values": dict(occlusion_values),
        "issues": issues,
        "ground_truth_overlays_saved": samples,
        "samples": sample_files,
    }


def save_distributions(report, output):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    charts = (
        ("objects_per_declared_image", "Objects per image", "Images"),
        ("annotations_per_category", "Category", "Annotations"),
        ("image_dimensions", "Image dimensions (pixels)", "Decoded images"),
    )
    for field, x_label, y_label in charts:
        categories = list(dict.fromkeys(key for split in report.values() for key in split[field]))
        if field == "objects_per_declared_image":
            categories.sort(key=int)
        if not categories:
            continue
        figure, axis = plt.subplots(figsize=(max(7, min(16, len(categories) * 0.45)), 4.5))
        x = np.arange(len(categories))
        width = 0.8 / len(report)
        for index, (split, values) in enumerate(report.items()):
            axis.bar(x + (index - (len(report) - 1) / 2) * width,
                     [values[field].get(key, 0) for key in categories],
                     width=width, label=split)
        axis.set_xticks(x, categories, rotation=45 if len(categories) > 8 else 0)
        axis.set(xlabel=x_label, ylabel=y_label)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / f"{field}.png", dpi=160)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    root = args.images.resolve()
    if not root.is_dir() or args.samples < 0:
        parser.error("Provide an image root and a nonnegative sample count")
    args.output.mkdir(parents=True, exist_ok=False)
    seen = {}
    report = {
        split: inspect_split(root, split, getattr(args, split), args.output, seen, args.samples)
        for split in ("train", "val", "test")
    }
    path = args.output / "audit.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_distributions(report, args.output)
    print(path)


if __name__ == "__main__":
    main()
