#!/usr/bin/env python3
"""Standalone G_mid (and G_high) Edit/F1evt computation from a saved evaluation output.

Context
-------
SpotCap reports the F3Set "Edit" / "F1evt" spotting metrics (frame-level, computed by
`spotcap.f3set_metrics.compute_edit_and_f1evt`) at the full attribute-vocabulary granularity
(29 attributes in `data/elements.json`), this is "G_high". TennisExpert's published Edit score
(81.2) uses the F3Set-Tennis official "G_mid" granularity instead: the same metric, but computed
after dropping 5 "shot outcome" attributes from the multi-hot encoding before building the
frame-level integer sequences. G_mid = the vocabulary is the official F3Set-Tennis order
(f3set-tennis/elements.txt) *minus its last 5 entries*: `approach`, `in`, `winner`, `forced-err`,
`unforced-err`. G_high and G_mid therefore differ only in which attribute columns are zeroed
before `multihot_to_int`; the Edit/F1evt formula itself is unchanged.

This script recomputes both granularities directly from a saved evaluation output that already
contains per-clip predicted events (`pred_events`) and ground-truth events (`gt_events`, or looked
up from a GT_TE json by clip/video id), NO GPU / model forward pass needed. It supports the two
output formats produced by this repo's eval scripts:

  1. "dynmem" format: a dict with an `outputs` list, each entry
     `{"video": ..., "pred_events": [{"frame": int, "attrs": [<vocab index int>, ...]}, ...]}`.
     Ground truth is looked up by `video` in a GT_TE json (--gt_json).
  2. "winner_spot" format: a dict with a `clips` list, each entry
     `{"video": ..., "num_frames": int,
       "pred_events": [{"frame": int, "attrs": [<token str>, ...]}, ...],
       "gt_events": [{"frame": int, "label": "near_ad_serve_-_-_W_-_in"}, ...]}`.
     Self-contained (no --gt_json needed), but still accepted if given (ignored).

Usage:
    python scripts/eval/compute_g_mid.py --pred <eval_output.json> --format {dynmem,winner_spot} \
        [--gt_json data/GT_TE_test_corrected.json] [--elements data/elements.json] \
        [--out results_g_mid.json]
"""
import argparse
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from spotcap.f3set_metrics import compute_edit_and_f1evt, multihot_to_int

# Official F3Set-Tennis attribute order (f3set-tennis/elements.txt): G_mid keeps the first 24,
# i.e. drops these 5 "shot outcome" attributes (named, not index-based, so this is robust to any
# vocabulary ordering as long as the names match).
G_MID_DROP = {"approach", "in", "winner", "forced-err", "unforced-err"}


def parse_label_tokens(label):
    """'near_ad_serve_-_-_W_-_in' -> ['near', 'ad', 'serve', 'W', 'in'] (drops '-' placeholders)."""
    return [t for t in label.split("_") if t and t != "-"]


def event_tokens(ev, idx2name):
    """Return the list of attribute-name tokens for one predicted or GT event dict.

    Handles three encodings of `attrs`/`label` seen across this repo's eval outputs:
      - pred_events[i]["attrs"] = list[int]   (vocab indices, "dynmem" format)
      - pred_events[i]["attrs"] = list[str]   (token names, "winner_spot" format)
      - gt_events[i]["label"]   = "_"-joined token string
    """
    if "attrs" in ev:
        attrs = ev["attrs"]
        if attrs and isinstance(attrs[0], int):
            return [idx2name[i] for i in attrs if 0 <= i < len(idx2name)]
        return list(attrs)
    if "label" in ev:
        return parse_label_tokens(ev["label"])
    raise ValueError(f"event has neither 'attrs' nor 'label': {ev}")


def frame_seq(events, num_frames, vocab, idx2name, drop):
    """Build a per-frame multi-hot-encoded-as-int sequence of length num_frames."""
    C = len(vocab)
    fine = [[0] * C for _ in range(num_frames)]
    for ev in events:
        f = ev["frame"]
        if not (0 <= f < num_frames):
            continue
        for tok in event_tokens(ev, idx2name):
            if tok in drop:
                continue
            idx = vocab.get(tok)
            if idx is None:
                continue
            fine[f][idx] = 1
    return [multihot_to_int(row) for row in fine]


def load_predictions(path, fmt):
    d = json.load(open(path))
    if fmt == "dynmem":
        return d["outputs"]  # list of {"video", "pred_events", ...}, no gt_events/num_frames
    if fmt == "winner_spot":
        return d["clips"]  # list of {"video", "num_frames", "pred_events", "gt_events"}
    raise ValueError(fmt)


def build_gt_index(gt_json_path):
    clips = json.load(open(gt_json_path))
    return {c["video"]: c for c in clips}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="saved eval output json (dynmem outputs[] or winner_spot clips[])")
    p.add_argument("--format", required=True, choices=["dynmem", "winner_spot"])
    p.add_argument("--gt_json", default=os.path.join(_REPO, "data", "GT_TE_test_corrected.json"),
                    help="only used for --format dynmem (pred_events has no embedded gt_events/num_frames)")
    p.add_argument("--elements", default=os.path.join(_REPO, "data", "elements.json"))
    p.add_argument("--out", default=None, help="optional: save {'g_high':..., 'g_mid':...} here")
    a = p.parse_args()

    vocab = json.load(open(a.elements))  # name -> index, 29 entries
    idx2name = [None] * len(vocab)
    for name, idx in vocab.items():
        idx2name[idx] = name
    missing = G_MID_DROP - set(vocab)
    if missing:
        raise SystemExit(f"G_MID_DROP names not found in vocabulary: {missing}, check --elements")

    records = load_predictions(a.pred, a.format)
    gt_index = build_gt_index(a.gt_json) if a.format == "dynmem" else None

    pred_g_high, gt_g_high, pred_g_mid, gt_g_mid = [], [], [], []
    n_skipped = 0
    for r in records:
        pred_events = r.get("pred_events")
        if pred_events is None:
            n_skipped += 1
            continue
        if a.format == "winner_spot":
            num_frames = r["num_frames"]
            gt_events = r["gt_events"]
        else:
            gt_clip = gt_index.get(r["video"])
            if gt_clip is None:
                n_skipped += 1
                continue
            num_frames = gt_clip["num_frames"]
            gt_events = gt_clip["events"]

        pred_g_high.append(frame_seq(pred_events, num_frames, vocab, idx2name, drop=()))
        gt_g_high.append(frame_seq(gt_events, num_frames, vocab, idx2name, drop=()))
        pred_g_mid.append(frame_seq(pred_events, num_frames, vocab, idx2name, drop=G_MID_DROP))
        gt_g_mid.append(frame_seq(gt_events, num_frames, vocab, idx2name, drop=G_MID_DROP))

    m_high = compute_edit_and_f1evt(pred_g_high, gt_g_high, delta=1)
    m_mid = compute_edit_and_f1evt(pred_g_mid, gt_g_mid, delta=1)

    print(f"[compute_g_mid] {a.pred} ({a.format}) n_clips={len(pred_g_high)} n_skipped={n_skipped}")
    print(f"  G_high : Edit={m_high['edit']:.2f}  F1evt={m_high['f1_evt']*100:.2f}%")
    print(f"  G_mid  : Edit={m_mid['edit']:.2f}  F1evt={m_mid['f1_evt']*100:.2f}%  "
          f"(drop={sorted(G_MID_DROP)})")

    if a.out:
        json.dump({"pred": a.pred, "format": a.format, "n_clips": len(pred_g_high), "n_skipped": n_skipped,
                   "g_high": m_high, "g_mid": m_mid, "g_mid_drop": sorted(G_MID_DROP)},
                  open(a.out, "w"), indent=2)
        print(f"  saved -> {a.out}")


if __name__ == "__main__":
    main()
