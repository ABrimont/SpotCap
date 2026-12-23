#!/usr/bin/env python3
"""Variant of couple_with_score.py that detects score changes with decode_global.track_global()
(global/retroactive plateau+DP decoder) instead of score_tracker.track() (strict sequential state
machine). Everything else (windowing, "keep the last candidate of a window", the 3 "keep everything"
fallbacks) is IDENTICAL to couple_with_score.py (this isolates the effect of the tracker/decoder
swap for an apples-to-apples comparison).

Context: score_tracker.track() only recovers 31-40% of the real score changes on 3 held-out matches
(Osaka-Brady, Raducanu-Fernandez, Djokovic-Alcaraz), because it gets permanently stuck after a single
durable OCR deviation of more than 2 points. That under-detection is why coupling with it made
segmentation F1 WORSE than no coupling at all on all 3 matches: many windows between two (sparse)
confirmed changes actually contain 2+ real points, and "keep only the last segment of the window"
silently drops the others. decode_global.track_global() recovers 70-79% of the real changes on the
same 3 matches (see session report), which should make this failure mode much rarer, this script
measures whether that is enough to flip the coupling from negative to positive, and re-tunes
`max_window_candidates` for the new, denser set of windows.

Usage: identical CLI to couple_with_score.py.
  python scripts/segmentation/couple_with_score_global.py --segments out/segments.json \
      --ocr out/ocr_continuous.jsonl --p1_name "Naomi Osaka" --p2_name "Jennifer Brady" \
      --out out/segments_coupled_global.json [--max_window_candidates N]
"""
import argparse
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if os.path.join(_REPO, "scripts", "ocr") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "scripts", "ocr"))
from score_tracker import display_order, name_key, parse  # noqa: E402
from decode_global import track_global  # noqa: E402


def couple(segments, reads, names, fps, pad_end=0, order=None, max_window_candidates=4):
    """Same contract/signature/logic as couple_with_score.couple(), except `track_global` replaces
    `track` to obtain the ordered list of score-change frames that delimit the windows."""
    if order is None:
        order = display_order(reads, names)
    changes, track_info = track_global(reads, fps, names, order)
    return couple_from_changes(segments, changes, track_info, reads, names, fps, pad_end=pad_end,
                                order=order, max_window_candidates=max_window_candidates)


def couple_from_changes(segments, changes, track_info, reads, names, fps, pad_end=0, order=None,
                         max_window_candidates=4):
    """Windowing-only half of couple(), taking an already-computed `changes`/`track_info` pair (from
    track_global, memoized by the caller) instead of recomputing it (track_global's DP is the same
    regardless of max_window_candidates, so a sweep over that parameter should call this directly to
    avoid redoing the (slow, ~10s/match) decoding for every value tried)."""
    if order is None:
        order = display_order(reads, names)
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
                         "(the decoder most likely missed a score change inside it) ; see module docstring")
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
