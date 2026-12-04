"""Regenerate release evidence from the upstream project's private local caches."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import random

import numpy as np

from metrics import iou, miss_breakdown


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def on_canvas(box, width, height, canvas):
    return [box[0] / width * canvas, box[1] / height * canvas,
            box[2] / width * canvas, box[3] / height * canvas]


def export_holdout(evaluation, output):
    results = load(evaluation / "test_results.json")
    source = evaluation / "test_predictions.json"
    source_sha = sha256(source)
    if source_sha != results["test_predictions_sha256"]:
        raise ValueError("Prediction cache fingerprint differs from the frozen report")
    cache = load(source)
    canvas = 1000
    sizes = {"full": "640", "highres": "1024"}
    frames = []
    for frame in cache["images"]:
        width, height = frame["original_wh"]
        stem = frame["stem"]
        frames.append({
            "truth": [on_canvas(box, width, height, canvas) for box in frame["reference_xyxy"]],
            "predictions": {
                size: [on_canvas(row, width, height, canvas) + [row[4]]
                       for row in cache["predictions_by_mode"][mode][stem]]
                for mode, size in sizes.items()
            },
        })
    random.Random(247).shuffle(frames)
    modes = {}
    official = {}
    for mode, size in sizes.items():
        lane = results["comparison"][mode]
        timings = [row["ms"] for row in lane["timing"]["elapsed_ms_by_image"]]
        modes[size] = {"threshold": lane["validation_operating_point"]["threshold"], "latency_ms": sorted(timings)}
        operating = lane["test_operating_metrics"]
        official[size] = {
            **lane["test_coco"],
            **{key: operating[key] for key in (
                "true_positives", "false_positives", "small_reference_objects", "small_recall",
            )},
            **{key: lane["timing"][key] for key in ("median_ms_per_image", "p95_ms_per_image")},
        }
    write(output / "holdout.json", {
        "frames": frames, "canvas": canvas, "patients": results["test_patients"],
        "match_iou": results["binding"]["settings"]["match_iou"],
        "small_fraction": results["small_area_fraction_max_inclusive"],
        "source_prediction_sha256": source_sha, "weights_sha256": results["binding"]["weights_sha256"],
        "modes": modes, "official": official,
    })


def choose_case(labels, dense_file, replay_file, raw_floor, workpoint):
    with np.load(replay_file, allow_pickle=False) as replay:
        views = {row["stem"]: row for row in json.loads(replay["frames"].item())}
    with np.load(dense_file, allow_pickle=False) as dense:
        stems = dense["stems"].tolist()
        offsets = dense["offsets"]
        boxes = dense["boxes_original"]
        scores = dense["scores"]
        indices = dense["head_index"]
    index = {stem: j for j, stem in enumerate(stems)}
    for label in labels:
        if label["reason"] != "after_score_floor_miss":
            continue
        stem, target = label["stem"], label["ref"]
        truth = views[stem]["truth"][target]
        final = [row for row in views[stem]["predictions"] if row[4] >= workpoint]
        if not final:
            continue
        best_final = max(final, key=lambda row: iou(row[:4], truth))
        if not 0.30 <= iou(best_final[:4], truth) <= 0.65:
            continue
        j = index[stem]
        eligible = [k for k in range(offsets[j], offsets[j + 1])
                    if indices[k] < 6400 and scores[k] > raw_floor]
        if not eligible:
            continue
        best = max(eligible, key=lambda k: iou(boxes[k], truth))
        if abs(iou(boxes[best], truth) - label["gated_iou"]) > 1e-5:
            continue
        scale = 1.0 / max(truth[2] - truth[0], truth[3] - truth[1])

        def normalize(box):
            return [float((box[0] - truth[0]) * scale), float((box[1] - truth[1]) * scale),
                    float((box[2] - truth[0]) * scale), float((box[3] - truth[1]) * scale)]

        return {
            "truth": normalize(truth),
            "p3": {"box": normalize(boxes[best]), "score": float(scores[best])},
            "final": {"box": normalize(best_final), "score": best_final[4]},
            "minimum_raw_score_exclusive": raw_floor, "final_threshold": workpoint,
            "iou_threshold": 0.75, "view_count": len(views),
        }
    raise ValueError("No geometrically verified representative case found")


def export_diagnostic(project, cache, output):
    teacher = project / "选择性定位研究" / "P3拟合教师.json"
    raw = load(teacher)
    rows = [{
        "matched_at_workpoint": row["old_strict"],
        "p3_iou_before_filter": row["ungated_iou"],
        "p3_iou_after_filter": row["gated_iou"],
    } for row in raw["labels"]]
    expected = {
        "after_score_floor": raw["counts"]["all"]["after_score_floor_miss"],
        "before_score_floor_only": raw["counts"]["all"]["score_floor_miss"],
        "no_qualifying_p3": raw["counts"]["all"]["predicted_geometry_missing"],
    }
    if miss_breakdown(rows, 0.75) != expected:
        raise ValueError("Evidence does not reconstruct the archived development counts")
    dense = cache / "fit_dense.npz"
    replay = cache / "fit_external_detector.npz"
    receipt = load(project / "选择性定位研究" / "P3压缩重放身份核验.json")
    case = choose_case(raw["labels"], dense, replay, 0.001, receipt["score_threshold"])
    random.Random(809).shuffle(rows)
    write(output / "diagnostic.json", {
        "patients": len(raw["fold_assignments"]), "views": case.pop("view_count"),
        "rows": rows, "case": case, "expected": expected, "source_teacher_sha256": sha256(teacher),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Upstream project root")
    parser.add_argument("--cache", type=Path, required=True, help="Upstream external_rois directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluation = args.project / "output" / "graz_v2_initial_certain_bounded" / "evaluation"
    export_holdout(evaluation, args.out)
    export_diagnostic(args.project, args.cache, args.out)


if __name__ == "__main__":
    main()
