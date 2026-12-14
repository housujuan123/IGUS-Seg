"""Class-wise boundary metrics for semantic segmentation.

The implementation follows the Boundary IoU mask-to-boundary construction and
uses the same image-diagonal-relative tolerance for Boundary IoU and BF-score.
Only compact, additive per-class counts are retained, so the results can be
merged exactly across distributed workers.
"""

from collections import OrderedDict
import math

import cv2
import numpy as np


STAT_KEYS = (
    "biou_intersection",
    "biou_union",
    "bf_pred_matched",
    "bf_pred_total",
    "bf_gt_matched",
    "bf_gt_total",
    "gt_pixels",
)


def new_boundary_stats(num_classes):
    return {key: np.zeros(num_classes, dtype=np.int64) for key in STAT_KEYS}


def boundary_radius(height, width, dilation_ratio):
    if dilation_ratio <= 0:
        raise ValueError("dilation_ratio must be positive")
    return max(1, int(round(dilation_ratio * math.sqrt(height * height + width * width))))


def mask_to_boundary(mask, radius):
    """Convert a binary mask to an inner boundary band of ``radius`` pixels."""
    mask = np.asarray(mask, dtype=np.uint8)
    height, width = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(
        padded,
        np.ones((3, 3), dtype=np.uint8),
        iterations=radius,
    )[1 : height + 1, 1 : width + 1]
    return (mask - eroded).astype(bool)


def dilate_binary(mask, radius):
    return cv2.dilate(
        np.asarray(mask, dtype=np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=radius,
    ).astype(bool)


def update_boundary_stats(
    stats,
    prediction,
    target,
    num_classes,
    ignore_label,
    dilation_ratio=0.02,
):
    """Accumulate dataset-level, per-class Boundary IoU and BF counts.

    Ignore pixels and a ``radius``-wide neighborhood around them are excluded,
    preventing the edge of an unlabeled region from becoming a false semantic
    boundary.
    """
    prediction = np.asarray(prediction, dtype=np.int64)
    target = np.asarray(target, dtype=np.int64)
    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target must have identical shapes at the original "
            "annotation resolution, got {} and {}".format(prediction.shape, target.shape)
        )

    valid = target != ignore_label
    if not np.any(valid):
        return

    invalid_pred = np.unique(prediction[valid][
        (prediction[valid] < 0) | (prediction[valid] >= num_classes)
    ])
    invalid_gt = np.unique(target[valid][
        (target[valid] < 0) | (target[valid] >= num_classes)
    ])
    if invalid_pred.size or invalid_gt.size:
        raise ValueError(
            "Labels outside [0, {}) found: prediction={}, target={}".format(
                num_classes, invalid_pred.tolist(), invalid_gt.tolist()
            )
        )

    stats["gt_pixels"] += np.bincount(
        target[valid], minlength=num_classes
    )[:num_classes].astype(np.int64)

    height, width = target.shape
    radius = boundary_radius(height, width, dilation_ratio)

    if np.all(valid):
        score_region = valid
    else:
        # Boundaries caused only by the transition into an ignore region are
        # undefined and must not count as either correct or incorrect.
        score_region = ~dilate_binary(~valid, radius)

    class_ids = np.union1d(np.unique(prediction[valid]), np.unique(target[valid]))
    for class_id in class_ids:
        class_id = int(class_id)
        pred_mask = (prediction == class_id) & valid
        gt_mask = (target == class_id) & valid

        pred_boundary = mask_to_boundary(pred_mask, radius) & score_region
        gt_boundary = mask_to_boundary(gt_mask, radius) & score_region

        intersection = pred_boundary & gt_boundary
        union = pred_boundary | gt_boundary
        stats["biou_intersection"][class_id] += int(intersection.sum())
        stats["biou_union"][class_id] += int(union.sum())

        pred_total = int(pred_boundary.sum())
        gt_total = int(gt_boundary.sum())
        stats["bf_pred_total"][class_id] += pred_total
        stats["bf_gt_total"][class_id] += gt_total

        if pred_total:
            gt_tolerance = dilate_binary(gt_boundary, radius)
            stats["bf_pred_matched"][class_id] += int(
                (pred_boundary & gt_tolerance).sum()
            )
        if gt_total:
            pred_tolerance = dilate_binary(pred_boundary, radius)
            stats["bf_gt_matched"][class_id] += int(
                (gt_boundary & pred_tolerance).sum()
            )


def merge_boundary_stats(stats_list):
    if not stats_list:
        raise ValueError("stats_list must not be empty")
    merged = new_boundary_stats(len(stats_list[0]["gt_pixels"]))
    for stats in stats_list:
        for key in STAT_KEYS:
            merged[key] += np.asarray(stats[key], dtype=np.int64)
    return merged


def _safe_divide(numerator, denominator):
    result = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def summarize_boundary_stats(stats, class_names, excluded_class_names=()):
    """Return percentage-valued macro and per-class boundary metrics."""
    class_names = list(class_names)
    if len(class_names) != len(stats["gt_pixels"]):
        raise ValueError("class_names and statistics have different lengths")

    biou = _safe_divide(stats["biou_intersection"], stats["biou_union"])
    precision = _safe_divide(stats["bf_pred_matched"], stats["bf_pred_total"])
    recall = _safe_divide(stats["bf_gt_matched"], stats["bf_gt_total"])
    bf = _safe_divide(2.0 * precision * recall, precision + recall)

    excluded = {name.casefold() for name in excluded_class_names}
    included = np.array(
        [name.casefold() not in excluded for name in class_names], dtype=bool
    )
    valid_gt = stats["gt_pixels"] > 0
    valid_biou = included & valid_gt & (stats["biou_union"] > 0)
    valid_bf = included & valid_gt & (stats["bf_gt_total"] > 0)

    results = OrderedDict()
    results["mBIoU"] = 100.0 * float(biou[valid_biou].mean()) if np.any(valid_biou) else float("nan")
    results["mBF"] = 100.0 * float(bf[valid_bf].mean()) if np.any(valid_bf) else float("nan")
    results["BoundaryPrecision"] = (
        100.0 * float(precision[valid_bf].mean()) if np.any(valid_bf) else float("nan")
    )
    results["BoundaryRecall"] = (
        100.0 * float(recall[valid_bf].mean()) if np.any(valid_bf) else float("nan")
    )

    for index, name in enumerate(class_names):
        results["BIoU-{}".format(name)] = (
            100.0 * float(biou[index])
            if valid_gt[index] and stats["biou_union"][index] > 0
            else float("nan")
        )
        results["BF-{}".format(name)] = (
            100.0 * float(bf[index])
            if valid_gt[index] and stats["bf_gt_total"][index] > 0
            else float("nan")
        )
    return results

