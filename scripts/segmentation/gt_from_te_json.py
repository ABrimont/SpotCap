#!/usr/bin/env python3
"""Ground-truth point boundaries of a held-out match, straight from the released annotations.

The TennisVL / GT_TE rally clips are named `<match>_<frame_start>_<frame_end>` (frame numbers in the
SOURCE video, see scripts/segmentation/eval_segments.py). For a match entirely in the test (or train)
split, this gives the point boundaries needed by eval_segments.py without downloading the rally clips
themselves, only the released `data/GT_TE_*_corrected.json` is needed.

Usage:
  python scripts/segmentation/gt_from_te_json.py --te_json data/GT_TE_test_corrected.json \
      --match 20210220-W-Australian_Open-F-Naomi_Osaka-Jennifer_Brady --out gt_points.json
Then:
  python scripts/segmentation/eval_segments.py --pred out/segments.json --gt gt_points.json
"""
import argparse
import json
import re


def gt_points(te_json, match):
    """-> sorted [[frame_start, frame_end], ...] for every rally of `match` in `te_json`."""
    rows = [c for c in json.load(open(te_json)) if re.sub(r"_\d+_\d+$", "", c["video"]) == match]
    if not rows:
        raise SystemExit(f"no rally of match {match!r} in {te_json}")
    pts = sorted(tuple(int(x) for x in c["video"].rsplit("_", 2)[1:]) for c in rows)
    fps = {c["fps"] for c in rows}
    if len(fps) > 1:
        raise SystemExit(f"inconsistent fps for {match!r} in {te_json}: {fps}")
    return pts, fps.pop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--te_json", required=True, help="data/GT_TE_test_corrected.json or the train file")
    ap.add_argument("--match", required=True, help="match id, i.e. the clip name without its _<start>_<end> suffix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pts, fps = gt_points(a.te_json, a.match)
    json.dump(pts, open(a.out, "w"))
    print(f"{len(pts)} points, fps={fps} -> {a.out}")


if __name__ == "__main__":
    main()
