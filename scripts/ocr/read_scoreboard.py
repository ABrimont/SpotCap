#!/usr/bin/env python3
"""Per-clip scoreboard reader: score state + server for PRE-CUT rally clips, no ground truth needed.

  1. 3 frames per clip (50 % of the clip = main frame ; 25 % and 62 % = fallbacks if the score bug is absent)
  2. score-bug localisation: MobileNetV3 spotter, MEDIAN box PER MATCH (--match_regex) + margin
  3. reading: fine-tuned crop VLM (Qwen3-VL-2B + LoRA "crop2b_full") -> lines "[*]NAME;sets;games;points"
     in display order
  4. the main frame is read first, fallbacks only if it yields NONE ; server = VLM, cross-checked by the
     dedicated CNN (field server_cnn)
  5. (optional, --match_rule) service-alternation rule per set at match level (degraded the server
     accuracy in our tests: kept as an anomaly detector, off by default)

Output JSONL, one line per clip:
  {"video", "top": {"name","set","game","point"}, "bottom": {...}, "server": "top|bottom|null",
   "server_cnn": "top|bottom", "p_bottom_cnn": float, "n_frames_read": k, "agree": bool}
Names are returned as displayed (surname in capitals): the caller maps top/bottom to its players.

Measured with these weights on the full test pool (4 671 clips, 19 unseen matches, 4 Grand Slams
2019-2025): 98.05 % of clips entirely correct (6 score fields + server). Broadcast graphics outside
that distribution are not covered by this number.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/ocr/read_scoreboard.py --clips_dir <dir of .mp4> --out state.jsonl
      [--list files.txt] [--lora weights/ocr_scoreboard] [--bs 64]
Clip names must allow grouping by match: by default the `_<start>_<end>` suffix is stripped.
"""
import argparse
import collections
import glob
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoreboard_common import (DEFAULT_LORA, DEFAULT_SERVER_CNN, DEFAULT_SPOTTER, W, H, dump_jsonl, load_vlm,  # noqa: E402
                               median_box, parse_raw, read_crops, server_cnn_probs, spot_boxes, to_pil)


def grab(path, fracs=(0.5, 0.25, 0.62)):
    import decord
    vr = decord.VideoReader(path, width=W, height=H, num_threads=1)
    n = len(vr)
    idx = [max(4, min(n - 2, int(round(fr * n)))) for fr in fracs]
    return to_pil(vr.get_batch(idx))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips_dir")
    ap.add_argument("--list", help="text file, one .mp4 path per line (instead of --clips_dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", default=DEFAULT_LORA)
    ap.add_argument("--cnn", default=DEFAULT_SERVER_CNN)
    ap.add_argument("--spotter", default=DEFAULT_SPOTTER)
    ap.add_argument("--match_regex", default=r"_\d+_\d+$", help="removed from the clip name to get the match id")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--match_rule", action="store_true")
    a = ap.parse_args()
    if not (a.list or a.clips_dir):
        ap.error("give --clips_dir or --list")
    files = [l.strip() for l in open(a.list) if l.strip()] if a.list else sorted(glob.glob(os.path.join(a.clips_dir, "*.mp4")))
    T0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(grab, files))
    t_dec = time.time() - T0
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    mids = [re.sub(a.match_regex, "", n) for n in names]
    flat = [(i, im) for i, fs in enumerate(frames) for im in fs]

    # --- 2. spotter, median box per match
    P = spot_boxes([im for _, im in flat], a.spotter)
    bym = collections.defaultdict(list)
    for (i, _), p in zip(flat, P):
        bym[mids[i]].append(p)
    box = {m: median_box(v) for m, v in bym.items()}
    crops = [im.crop(box[mids[i]]) for i, im in flat]
    t_spot = time.time() - T0 - t_dec

    # --- 4b. server CNN (cross-check)
    pb = server_cnn_probs(crops, a.cnn)
    t_cnn = time.time() - T0 - t_dec - t_spot

    # --- 3. VLM: main frame first, fallbacks only for clips still unreadable
    model, proc, prompt = load_vlm(a.lora)
    t1 = time.time()
    raws = [None] * len(flat)
    n_vlm = 0
    pos = collections.defaultdict(list)
    for j, (i, _) in enumerate(flat):
        pos[i].append(j)
    todo = list(range(len(files)))
    for rank in range(3):
        ids = [pos[i][rank] for i in todo if len(pos[i]) > rank]
        if not ids:
            break
        for j, t in zip(ids, read_crops(model, proc, prompt, [crops[j] for j in ids], a.scale, a.bs)):
            raws[j] = t
        n_vlm += len(ids)
        todo = [i for i in todo if len(pos[i]) > rank and parse_raw(raws[pos[i][rank]]) is None]
    t_vlm = time.time() - t1

    # --- 4. vote over the frames read
    per = collections.defaultdict(list)
    for (i, _), raw, p in zip(flat, raws, pb):
        if raw is not None:
            per[i].append((parse_raw(raw), p))
    res = []
    for i, n in enumerate(names):
        rd = [r for r, _ in per[i] if r is not None]
        ps = [p for r, p in per[i] if r is not None] or [p for _, p in per[i]]
        o = {"video": n, "top": None, "bottom": None, "server": None, "n_frames_read": len(rd)}
        if rd:
            for j, key in enumerate(("top", "bottom")):
                o[key] = {"name": collections.Counter(r[j][0] for r in rd).most_common(1)[0][0]} | {
                    f: collections.Counter(r[j][1 + q] for r in rd).most_common(1)[0][0]
                    for q, f in enumerate(("set", "game", "point"))}
            c = collections.Counter("top" if r[0][4] and not r[1][4] else "bottom" if r[1][4] and not r[0][4] else None
                                    for r in rd)
            c.pop(None, None)
            o["server"] = c.most_common(1)[0][0] if c else None
        if ps:
            o["p_bottom_cnn"] = round(float(np.mean(ps)), 4)
            o["server_cnn"] = "bottom" if o["p_bottom_cnn"] > 0.5 else "top"
            if o["server"] is None and rd:
                o["server"] = o["server_cnn"]
            o["agree"] = o["server"] == o["server_cnn"]
        res.append(o)

    if a.match_rule:   # service alternation per set
        grp = collections.defaultdict(collections.Counter)

        def key(o, m):
            try:
                s = int(o["top"]["set"]) + int(o["bottom"]["set"])
                g1, g2 = int(o["top"]["game"]), int(o["bottom"]["game"])
            except Exception:
                return None
            return None if (g1 == 6 and g2 == 6) else ((m, s), (g1 + g2) % 2)

        flip = {"top": "bottom", "bottom": "top"}
        for o, m in zip(res, mids):
            k = key(o, m) if o["top"] and o["server"] else None
            if k:
                grp[k[0]][o["server"] if k[1] == 0 else flip[o["server"]]] += 1
        for o, m in zip(res, mids):
            k = key(o, m) if o["top"] else None
            if k and grp[k[0]] and sum(grp[k[0]].values()) >= 3:
                top = grp[k[0]].most_common(1)[0]
                if top[1] / sum(grp[k[0]].values()) >= 0.7:
                    o["server_raw"] = o["server"]
                    o["server"] = top[0] if k[1] == 0 else flip[top[0]]

    dump_jsonl(res, a.out)
    tot = time.time() - T0
    print(f"{len(files)} clips, {len(flat)} frames in {tot:.1f}s ({len(files) / tot:.1f} clips/s): decode {t_dec:.1f}s, "
          f"spotter {t_spot:.1f}s, CNN {t_cnn:.1f}s, VLM {t_vlm:.1f}s ({n_vlm} crops) ; boxes/match: {dict(list(box.items())[:3])}")


if __name__ == "__main__":
    main()
