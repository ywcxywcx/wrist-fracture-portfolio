"""Replay frozen detector metrics and walk through one representative miss."""

import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np

from metrics import coco_ap, iou, miss_breakdown, workpoint
from visuals import breakdown_figure, case_figure, synthetic_demo


ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(holdout):
    print(f"Formal holdout: {len(holdout['frames'])} images, {holdout['patients']} patients")
    print("Input   AP50     AP50:95  Small@50  FP/img  FP  Median ms  P95 ms")
    for mode, settings in holdout["modes"].items():
        canvas = holdout["canvas"]
        ap = coco_ap(holdout["frames"], mode, canvas)
        operating = workpoint(
            holdout["frames"], mode, settings["threshold"], holdout["match_iou"],
            holdout["small_fraction"], canvas,
        )
        times = settings["latency_ms"]
        timing = {"median_ms_per_image": np.median(times), "p95_ms_per_image": np.percentile(times, 95)}
        combined = {**ap, **operating, **timing}
        for key, expected in holdout["official"][mode].items():
            if not isclose(combined[key], expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{mode} {key}: {combined[key]} differs from the formal report ({expected})")
        print(f"{mode:>5}  {ap['AP50']:>7.2%}  {ap['AP50_95']:>7.2%}   "
              f"{operating['small_true_positives']:>2}/{operating['small_reference_objects']:<2}"
              f"    {operating['false_positives_per_image']:.3f}  {operating['false_positives']:>2}"
              f"    {timing['median_ms_per_image']:>7.2f}  {timing['p95_ms_per_image']:>7.2f}")
    print("AP, operating counts and archived timing percentiles agree with the frozen report.")


def diagnostic(source, out):
    case = source["case"]
    threshold = case["iou_threshold"]
    counts = miss_breakdown(source["rows"], threshold)
    if counts != source["expected"]:
        raise ValueError("Development miss breakdown differs from the frozen audit")
    p3_iou = iou(case["truth"], case["p3"]["box"])
    final_iou = iou(case["truth"], case["final"]["box"])
    if not (case["p3"]["score"] > case["minimum_raw_score_exclusive"]
            and case["final"]["score"] >= case["final_threshold"]
            and p3_iou >= threshold > final_iou):
        raise ValueError("Example does not reproduce the intended stage transition")
    out.mkdir(parents=True, exist_ok=True)
    breakdown_figure(out / "miss-breakdown.png", counts, source["patients"], source["views"])
    case_figure(out / "real-case.png", case)
    print(f"Development: {source['patients']} patients, {source['views']} images, "
          f"{len(source['rows'])} reference boxes, {sum(counts.values())} strict misses.")
    print("P3 after score filtering / P3 before only / no qualifying P3:",
          counts["after_score_floor"], counts["before_score_floor_only"], counts["no_qualifying_p3"])
    print(f"Example: after-filter P3 IoU={p3_iou:.4f}, best final IoU={final_iou:.4f}, "
          f"strict cutoff={threshold:.2f}.")
    print(f"Figures: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("replay", "diagnostic", "demo"))
    parser.add_argument("--out", type=Path, default=Path("runs"), help="Directory for generated images")
    args = parser.parse_args()
    if args.command == "replay":
        replay(load(ROOT / "evidence" / "holdout.json"))
    elif args.command == "diagnostic":
        diagnostic(load(ROOT / "evidence" / "diagnostic.json"), args.out)
    else:
        print(json.dumps(synthetic_demo(args.out), indent=2))
        print(f"Synthetic exercise: {args.out.resolve()}")


if __name__ == "__main__":
    main()
