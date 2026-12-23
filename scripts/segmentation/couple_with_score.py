#!/usr/bin/env python3
"""Couple the raw point segments (spot_continuous.py) with the OCR score stream (score_tracker.py) to
remove spurious segmentation false positives.

Diagnostic on the one match where dense OCR and point segmentation coexist on the same frame base
(ATP Rome 2025 final): within the windows delimited by two CONSECUTIVE OCR score changes, whenever
several raw segments fall in the same window, the true point is always the LAST one (never the
first), replays, net-cord review graphics and other false positives systematically precede the real
point inside a window, never follow it. Keeping only the last raw segment of each inter-score-change
window removed 39/40 (97.5 %) of the segmentation false positives on that match, without losing any
of its 128 confirmed points.

Rule implemented here:
  1. track the OCR stream with score_tracker.track() -> ordered list of score-change frames ;
  2. these frames cut the video into windows ; a raw segment is assigned to the window that contains
     its "last shot" frame (frame_end - pad_end, the same reference score_tracker.py itself uses to
     read the score at the end of a point) ;
  3. in a window with >= 2 candidate segments, keep only the LAST one ;
  4. FALLBACK to keeping every raw segment of the window, unfiltered, when the rule cannot be trusted:
       - the window holds 0 candidate segments (an OCR-visible score change with no matching detection
         at all, nothing to filter, and inventing a segment would be worse than missing one) ;
       - the window holds no OCR read that actually parses as the two expected players, in the
         expected order (`score_tracker.parse` returns None for every read of the window), the OCR
         is unavailable or unreliable over that passage, so the window boundaries themselves cannot be
         trusted and the segmentation falls back to its own raw output there.
A cruder, UNIDIRECTIONAL variant tried first in development ("keep a segment only if a score change
follows within 200 frames", without the "last of the window" logic) lost 15 points of recall for a
much smaller precision gain, the windowing above is required, a naive fusion is not enough.

A THIRD fallback, added after validating against real GT (not just the OCR-change proxy): a window
is also considered unreliable, and falls back to keeping every raw segment unfiltered, when it holds
more than `max_window_candidates` segments (default 4; the Rome diagnostic never saw more than 3 in
a trustworthy window). On a held-out match, the OCR score tracker (score_tracker.track) can fail to
observe a confident, exact 0-0/0-0 reading at the true start of a set (noise or a delayed score-bug
lock-on) and then stay un-bootstrapped (`track_info["final_state"]` stuck well short of the real
final score is the symptom). Without this guard, EVERY raw segment of the un-tracked stretch (which
can be dozens of real points) collapses into one giant "window" bounded by the two surrounding score
changes and only its LAST segment survives: a silent, catastrophic loss of recall that "no valid OCR
read in the window" alone does not catch, because the OCR readings are individually readable, they
just never cross into a change the tracker accepts.

Usage:
  python scripts/segmentation/couple_with_score.py --segments out/segments.json --ocr out/ocr_continuous.jsonl \
      --p1_name "Naomi Osaka" --p2_name "Jennifer Brady" --out out/segments_coupled.json
`--ocr` is the raw JSONL of read_scoreboard_continuous.py (NOT score_tracker.py's output: this script
calls score_tracker.track() itself, so it also works from a dense OCR stream that was never scored
into points_with_score.json). The output has the same schema as segments.json (readable by
eval_segments.py) plus a "coupling" block with per-window diagnostics.
"""
import argparse
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if os.path.join(_REPO, "scripts", "ocr") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "scripts", "ocr"))
from score_tracker import display_order, name_key, parse, track  # noqa: E402


def couple(segments, reads, names, fps, pad_end=0, order=None, max_window_candidates=4):
    """segments: list of {"frame_start", "frame_end", ...} (any extra keys are kept). reads: raw OCR
    JSONL rows. names: [key1, key2] (score_tracker.name_key of each player).
    -> (kept_segments, info). `kept_segments` is `segments` filtered in place (same dicts), with
    "window_idx" and "window_fallback" added to every one."""
    if order is None:
        order = display_order(reads, names)
    changes, track_info = track(reads, fps, names, order)
    change_frames = [c["frame"] for c in changes]
    valid_frames = sorted(r["frame"] for r in reads if parse(r, names, order) is not None)
    bounds = [-1] + change_frames + [float("inf")]

    def assoc(s):
        return s["frame_end"] - pad_end

    segs = sorted(segments, key=assoc)
    windows = [[] for _ in range(len(bounds) - 1)]
    wi = 0
    for s in segs:
        a = assoc(s)
        while wi < len(bounds) - 2 and a > bounds[wi + 1]:
            wi += 1
        windows[wi].append(s)

    def has_ocr_coverage(lo, hi):
        import bisect
        i = bisect.bisect_right(valid_frames, lo)
        j = bisect.bisect_right(valid_frames, hi)
        return j > i

    def jbound(x):
        return None if x in (-1, float("inf")) else int(x)

    kept, win_info = [], []
    for i, cand in enumerate(windows):
        lo, hi = bounds[i], bounds[i + 1]
        if not cand:
            win_info.append(dict(lo=jbound(lo), hi=jbound(hi), n_candidates=0, n_kept=0, fallback=False))
            continue
        covered = has_ocr_coverage(lo, hi)
        too_many = len(cand) > max_window_candidates
        if len(cand) == 1 or not covered or too_many:
            for s in cand:
                s["window_idx"], s["window_fallback"] = i, (not covered or too_many)
            kept.extend(cand)
            win_info.append(dict(lo=jbound(lo), hi=jbound(hi), n_candidates=len(cand), n_kept=len(cand),
                                  fallback=(not covered or too_many), fallback_reason="too_many" if too_many else ("no_ocr" if not covered else None)))
        else:
            last = max(cand, key=assoc)
            last["window_idx"], last["window_fallback"] = i, False
            kept.append(last)
            win_info.append(dict(lo=jbound(lo), hi=jbound(hi), n_candidates=len(cand), n_kept=1, fallback=False))
    kept.sort(key=lambda s: s["frame_start"])
    for i, s in enumerate(kept):
        s["idx"] = i
    info = dict(n_segments_in=len(segments), n_segments_out=len(kept), n_dropped=len(segments) - len(kept),
                n_windows=len(win_info), n_windows_filtered=sum(1 for w in win_info if w["n_candidates"] > 1 and not w["fallback"]),
                n_windows_fallback=sum(1 for w in win_info if w["fallback"]),
                n_windows_fallback_no_ocr=sum(1 for w in win_info if w.get("fallback_reason") == "no_ocr"),
                n_windows_fallback_too_many=sum(1 for w in win_info if w.get("fallback_reason") == "too_many"),
                n_windows_empty=sum(1 for w in win_info if w["n_candidates"] == 0),
                max_window_candidates=max_window_candidates,
                n_score_changes=len(changes), track_info=track_info, windows=win_info)
    return kept, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", required=True, help="segments.json written by spot_continuous.py")
    ap.add_argument("--ocr", required=True, help="OCR JSONL written by read_scoreboard_continuous.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--p1_name", required=True)
    ap.add_argument("--p2_name", required=True)
    ap.add_argument("--max_window_candidates", type=int, default=4,
                    help="fall back to the raw segments of a window holding more than this many candidates "
                         "(the tracker most likely missed a score change inside it) ; see module docstring")
    a = ap.parse_args()
    seg = json.load(open(a.segments))
    reads = [json.loads(l) for l in open(a.ocr)]
    names = [name_key(a.p1_name), name_key(a.p2_name)]
    kept, info = couple(seg["segments"], reads, names, seg["fps"], seg.get("hp", {}).get("pad_end", 0),
                        max_window_candidates=a.max_window_candidates)
    out = dict(seg)
    out["segments"] = kept
    out["coupling"] = info
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ("windows", "track_info")}, indent=1))


if __name__ == "__main__":
    main()
