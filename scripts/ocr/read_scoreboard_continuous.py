#!/usr/bin/env python3
"""Continuous scoreboard reader: one read every --interval_s seconds over a FULL match video.

Same models as read_scoreboard.py (spotter + crop VLM "crop2b_full"), but on the source video instead
of pre-cut clips, and with a single read per instant (no 3-frame fallback): the goal is a DENSE stream
of readings in which score_tracker.py detects score changes, not maximum per-instant reliability.

  1. the score bug is located ONCE per video: median of the spotter boxes over --box_sample evenly
     spaced sampled frames (0 = every sampled frame, as in the original validation run, at the cost
     of decoding the video twice) ;
  2. every sampled frame is cropped to that box and read by the VLM.

Output JSONL, one line per read:
  {"frame": int, "raw": str, "rows": [[name, sets, games, points, is_server], [..]] | null}
(rows = top row then bottom row, as displayed ; null when no score bug is readable).

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/ocr/read_scoreboard_continuous.py --video match.mp4 --out ocr.jsonl
      [--interval_s 1.0] [--start_frame 0] [--end_frame N] [--lora weights/ocr_scoreboard]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoreboard_common import (DEFAULT_LORA, DEFAULT_SPOTTER, W, H, dump_jsonl, load_vlm, median_box,  # noqa: E402
                               parse_raw, read_crops, spot_boxes, to_pil)


def read_video(video, out, fps=None, interval_s=1.0, start_frame=0, end_frame=None, lora=DEFAULT_LORA,
               spotter=DEFAULT_SPOTTER, bs=64, scale=1.5, box_sample=512, device="cuda", decode_chunk=512):
    """Runs the continuous reader, writes `out` (JSONL) and returns (reads, box)."""
    import decord
    vr = decord.VideoReader(video, width=W, height=H, num_threads=4)
    n_total = len(vr)
    fps = float(fps or vr.get_avg_fps())
    end_frame = n_total - 1 if end_frame is None else min(end_frame, n_total - 1)
    step = max(1, int(round(interval_s * fps)))
    idxs = list(range(start_frame, end_frame, step))
    print(f"[ocr] {len(idxs)} frames to read, step={step} frames (~{interval_s}s)", flush=True)
    if not idxs:
        dump_jsonl([], out)
        return [], None
    T0 = time.time()

    def decode(ii):
        return to_pil(vr.get_batch(ii))

    # --- 1. score-bug box (median over the sample)
    if box_sample and len(idxs) > box_sample:
        sample = [idxs[int(round(k))] for k in np.linspace(0, len(idxs) - 1, box_sample)]
    else:
        sample = idxs
    boxes = []
    for k in range(0, len(sample), decode_chunk):
        boxes.append(spot_boxes(decode(sample[k:k + decode_chunk]), spotter, device))
    box = median_box(np.concatenate(boxes))
    t_spot = time.time() - T0
    print(f"[ocr] score-bug box {box} (median of {len(sample)} frames) in {t_spot:.1f}s", flush=True)

    # --- 2. VLM reading, streamed by chunks
    model, proc, prompt = load_vlm(lora, device)
    reads = []
    for k in range(0, len(idxs), decode_chunk):
        ii = idxs[k:k + decode_chunk]
        crops = [im.crop(box) for im in decode(ii)]
        for i, raw in zip(ii, read_crops(model, proc, prompt, crops, scale, bs, device)):
            reads.append({"frame": i, "raw": raw, "rows": parse_raw(raw)})
        print(f"  [ocr] {len(reads)}/{len(idxs)} reads {time.time() - T0:.0f}s", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    dump_jsonl(reads, out)
    tot = time.time() - T0
    n_none = sum(r["rows"] is None for r in reads)
    print(f"[ocr] {len(reads)} reads in {tot:.1f}s ({len(reads) / tot:.1f}/s) ; {n_none}/{len(reads)} unreadable -> {out}",
          flush=True)
    return reads, box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None, help="default: read from the video")
    ap.add_argument("--interval_s", type=float, default=1.0)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--end_frame", type=int, default=None)
    ap.add_argument("--lora", default=DEFAULT_LORA)
    ap.add_argument("--spotter", default=DEFAULT_SPOTTER)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--box_sample", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    read_video(a.video, a.out, a.fps, a.interval_s, a.start_frame, a.end_frame, a.lora, a.spotter, a.bs, a.scale,
               a.box_sample, a.device)


if __name__ == "__main__":
    main()
