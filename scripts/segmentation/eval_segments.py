#!/usr/bin/env python3
"""Score predicted point segments against ground-truth point boundaries (no GPU).

Metrics (same definitions as the calibration that selected `spot_continuous.DEFAULT_HP`):
  precision / recall / f1 : greedy one-to-one matching, a predicted segment matches a GT point when
                            IoU >= 0.3 ;
  any_overlap             : share of GT points touched by at least one predicted segment ;
  overseg_rate            : share of GT points cut into >= 2 predicted segments ;
  underseg                : predicted segments covering >= 2 GT points ;
  spurious_rate           : share of predicted segments overlapping no GT point ;
  mean_start_off / mean_end_off : mean |boundary error| in frames over matched pairs.

Usage:
  python scripts/segmentation/eval_segments.py --pred out/segments.json --gt gt_points.json
  python scripts/segmentation/eval_segments.py --pred out/segments.json --gt_clips_dir clips/ --match <match_id>
`--gt` is a JSON list of [frame_start, frame_end] in source-video frames; `--gt_clips_dir` instead
reads them from clip file names `<match_id>_<frame_start>_<frame_end>.mp4` (the naming used by the
rally clips GT_TE_*.json refers to).
"""
import argparse
import json
import os

import numpy as np


def counts(preds, gts):
    """preds, gts: lists of (start, end), gts sorted and non-overlapping -> raw counters."""
    gs = np.array([g[0] for g in gts])
    ge = np.array([g[1] for g in gts])
    used = np.zeros(len(gts), bool)
    nover = np.zeros(len(gts), int)
    spur = matched = multi = 0
    eo = so = 0.0
    for p in preds:
        lo = np.searchsorted(ge, p[0], "right")
        hi = np.searchsorted(gs, p[1], "left")
        best, bj = 0.0, -1
        n_ov = 0
        for j in range(lo, hi):
            inter = min(ge[j], p[1]) - max(gs[j], p[0])
            if inter <= 0:
                continue
            n_ov += 1
            nover[j] += 1
            if used[j]:
                continue
            v = inter / ((p[1] - p[0]) + (ge[j] - gs[j]) - inter)
            if v > best:
                best, bj = v, j
        spur += n_ov == 0
        multi += n_ov >= 2
        if bj >= 0 and best >= 0.3:
            used[bj] = True
            matched += 1
            eo += abs(p[1] - ge[bj])
            so += abs(p[0] - gs[bj])
    return dict(n_pred=len(preds), n_gt=len(gts), matched=matched, detected=int((nover > 0).sum()),
                overseg=int((nover >= 2).sum()), spurious=int(spur), underseg=int(multi),
                end_off=float(eo), start_off=float(so))


def agg(cs):
    """Micro-average a list of `counts` dictionaries (one per match)."""
    t = {k: sum(c[k] for c in cs) for k in cs[0]}
    P = t["matched"] / max(t["n_pred"], 1)
    R = t["matched"] / max(t["n_gt"], 1)
    return dict(precision=round(P, 3), recall=round(R, 3), f1=round(2 * P * R / max(P + R, 1e-9), 3),
                any_overlap=round(t["detected"] / max(t["n_gt"], 1), 3),
                overseg_rate=round(t["overseg"] / max(t["n_gt"], 1), 3),
                spurious_rate=round(t["spurious"] / max(t["n_pred"], 1), 3),
                mean_start_off=round(t["start_off"] / max(t["matched"], 1), 1),
                mean_end_off=round(t["end_off"] / max(t["matched"], 1), 1),
                **{k: t[k] for k in ("n_pred", "n_gt", "matched", "spurious", "overseg", "underseg")})


def gt_from_clip_names(clips_dir, match):
    r = []
    for f in os.listdir(clips_dir):
        if f.startswith(match + "_") and f.endswith(".mp4"):
            p = f[:-4].rsplit("_", 2)
            r.append((int(p[1]), int(p[2])))
    return sorted(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="segments.json written by spot_continuous.py")
    ap.add_argument("--gt", help="JSON list of [frame_start, frame_end]")
    ap.add_argument("--gt_clips_dir")
    ap.add_argument("--match", help="match id prefix of the clip names (with --gt_clips_dir)")
    a = ap.parse_args()
    preds = [(s["frame_start"], s["frame_end"]) for s in json.load(open(a.pred))["segments"]]
    if a.gt:
        gts = sorted(tuple(x) for x in json.load(open(a.gt)))
    elif a.gt_clips_dir and a.match:
        gts = gt_from_clip_names(a.gt_clips_dir, a.match)
    else:
        ap.error("give --gt, or --gt_clips_dir with --match")
    # Only score the part of the video covered by the GT (same convention as the calibration, which
    # scanned from 200 frames before the first GT point to 500 frames after the last one).
    lo, hi = gts[0][0] - 200, gts[-1][1] + 500
    preds = [p for p in preds if p[1] >= lo and p[0] <= hi]
    print(json.dumps(agg([counts(preds, gts)]), indent=1))


if __name__ == "__main__":
    main()
