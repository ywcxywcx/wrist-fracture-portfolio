"""Box evaluation carried over from the original portfolio evaluator."""

from contextlib import redirect_stdout
from io import StringIO

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a, b):
    intersection = box_area([
        max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]),
    ])
    union = box_area(a) + box_area(b) - intersection
    return intersection / union if union > 0 else 0.0


def workpoint(frames, mode, threshold, match_iou, small_fraction, canvas):
    hits = small_hits = false_alarms = targets = small_targets = 0
    for frame in frames:
        truth = frame["truth"]
        small = {j for j, box in enumerate(truth) if box_area(box) / canvas**2 <= small_fraction}
        targets += len(truth)
        small_targets += len(small)
        remaining = set(range(len(truth)))
        for prediction in sorted(frame["predictions"][mode], key=lambda row: -row[4]):
            if prediction[4] < threshold:
                break
            best = None
            best_iou = match_iou
            for j in sorted(remaining):
                overlap = iou(prediction[:4], truth[j])
                if overlap > best_iou or (overlap == best_iou and best is None):
                    best, best_iou = j, overlap
            if best is None:
                false_alarms += 1
            else:
                remaining.remove(best)
                hits += 1
                small_hits += int(best in small)
    return {
        "true_positives": hits,
        "false_positives": false_alarms,
        "false_positives_per_image": false_alarms / len(frames),
        "reference_objects": targets,
        "small_reference_objects": small_targets,
        "small_true_positives": small_hits,
        "small_recall": small_hits / small_targets if small_targets else None,
    }


def coco_ap(frames, mode, canvas):
    images, annotations, predictions = [], [], []
    categories = [{"id": 1, "name": "fracture"}]
    for image_id, frame in enumerate(frames, start=1):
        images.append({"id": image_id, "width": canvas, "height": canvas})
        for x1, y1, x2, y2 in frame["truth"]:
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            })
        for x1, y1, x2, y2, score in frame["predictions"][mode]:
            predictions.append({
                "image_id": image_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
            })
    if not annotations:
        return dict.fromkeys(("AP50_95", "AP50", "AP75"))
    with redirect_stdout(StringIO()):
        reference = COCO()
        reference.dataset = {"info": {}, "images": images, "annotations": annotations, "categories": categories}
        reference.createIndex()
        if predictions:
            proposed = reference.loadRes(predictions)
        else:
            proposed = COCO()
            proposed.dataset = {"images": images, "annotations": [], "categories": categories}
            proposed.createIndex()
        evaluator = COCOeval(reference, proposed, iouType="bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {
        name: float(evaluator.stats[index]) if evaluator.stats[index] >= 0 else None
        for index, name in enumerate(("AP50_95", "AP50", "AP75"))
    }


def miss_breakdown(rows, threshold):
    counts = {"after_score_floor": 0, "before_score_floor_only": 0, "no_qualifying_p3": 0}
    for row in rows:
        if row["matched_at_workpoint"]:
            continue
        if row["p3_iou_after_filter"] >= threshold:
            counts["after_score_floor"] += 1
        elif row["p3_iou_before_filter"] >= threshold:
            counts["before_score_floor_only"] += 1
        else:
            counts["no_qualifying_p3"] += 1
    return counts
