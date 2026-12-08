"""Bonus B: compare L-shape criteria (closeness / variance / area) by mean IoU on the same clusters.

Does not touch run_all.py, results.json or PIPELINE_DEFAULTS. Usage (from src/av/):

    python bonus_lshape.py                       # all three criteria
    python bonus_lshape.py --criteria closeness area
"""
import argparse
import json
import os

import run_all as R
from lidarlab import data as D
from lidarlab.ground import ransac_ground
from lidarlab.perception import PIPELINE_DEFAULTS, run_pipeline

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "bonus_lshape.json")


def compare(criteria):
    out = {}
    for setting in R.SETTINGS:
        acc = {c: [0, 0.0] for c in criteria}
        for seed in R.SEEDS:
            F = D.synthetic_frames(seed, setting, R.FRAMES)
            grounds = [ransac_ground(f["xyz"], **PIPELINE_DEFAULTS["ground"]) for f in F]
            for c in criteria:
                res = [run_pipeline(f["xyz"], ground_result=g, lshape={"criterion": c}) for f, g in zip(F, grounds)]
                s = R.score(F, res)
                acc[c][0] += s["tp"]
                acc[c][1] += s["mean_iou"] * s["tp"]
        out[setting] = {c: {"tp": n, "mean_iou": R.r6(t / n if n else 0.0)} for c, (n, t) in acc.items()}
        print(f"[bonus-B] {setting}: " + ", ".join(f"{c} mIoU {v['mean_iou']:.4f} (TP {v['tp']})" for c, v in out[setting].items()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--criteria", nargs="+", default=["closeness", "variance", "area"], choices=["closeness", "variance", "area"])
    args = ap.parse_args()
    res = compare(args.criteria)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {OUT}")
