"""Archived ARMBench box matching and size rules shared by analysis scripts."""

from collections import defaultdict

import numpy as np


def iou(a, b):
    intersect = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                           np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersect / np.maximum(area_a[:, None] + area_b[None] - intersect, 1e-8)


def sizes(boxes, shape):
    small_side = np.min(boxes[:, 2:] - boxes[:, :2], axis=1) * 320 / max(shape)
    return np.where(small_side < 16, "small", np.where(small_side < 32, "medium", "large"))


def targets(path, shape):
    xywh = np.array([line.split()[1:] for line in path.read_text().splitlines()],
                    dtype=np.float32).reshape(-1, 4)
    xywh = np.unique(xywh, axis=0)
    h, w = shape
    return np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2),
                          axis=1) * np.array([w, h, w, h], dtype=np.float32)


def classify(record, gt):
    scores = np.asarray(record["scores"], dtype=np.float32)
    boxes = np.asarray(record["boxes"], dtype=np.float32).reshape(-1, 4)
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    overlaps = iou(boxes, gt)
    matched = set()
    labels = []
    for row in overlaps:
        candidates = np.flatnonzero(row >= 0.5)
        free = [int(i) for i in candidates if i not in matched]
        if free:
            target = max(free, key=lambda i: row[i])
            matched.add(target)
            labels.append((target, False))
        else:
            labels.append((None, bool(len(candidates))))
    return boxes, scores, labels


def curves(events, n_target):
    if not events or not n_target:
        return np.array([]), np.array([])
    scores = np.array(list(events), dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    counts = np.array(list(events.values()), dtype=np.int64)[order].cumsum(axis=0)
    return counts[:, 0] / counts.sum(axis=1), counts[:, 0] / n_target


def bucket():
    return defaultdict(lambda: [0, 0])
