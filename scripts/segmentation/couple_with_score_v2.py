#!/usr/bin/env python3
"""Second attempt at coupling raw point segments (spot_continuous.py) with the OCR score stream, using
decode_global.track_global() (like couple_with_score_global.py) but trying to FIX the "keep only the
last candidate of a window" rule, which a manual audit (see audit_windows.py / analyze_window_features
.py in this session's scratchpad) showed to be wrong 66-85% of the time on the 3 held-out matches: most
windows with >=2 raw-segment candidates hold 2 (or more) REAL consecutive points that the OCR failed to
register a score change between (a true coverage gap: replay, crowd shot, scoreboard graphic hiding the
bug during the whole point, NOT a reasoning limit of decode_global, which already recovers 70-79% of
real score changes vs 31-46% for the old score_tracker.track()). Only a minority of windows (15-34%,
match-dependent) are the structurally similar case the user flagged explicitly: a first-serve fault
(itself a real, short rallied exchange that causes NO score change) immediately followed by the point
that is actually played out and DOES change the score ("keep only the last" is correct there, because
the fault and the point are everntually the SAME point for scoring purposes and the eval ground truth
may or may not even annotate the fault as its own segment).

====================================================================================================
HONEST NEGATIVE RESULT, read this before using this module for anything (see also the session's
final report for the full numbers). This module does NOT provide a reliable fix.
====================================================================================================
Before writing the decision rule below, every signal the task asked to try was measured directly
against which of these two situations was ACTUALLY true, for every "dropped-if-we-keep-last" candidate
of every ambiguous (2..max_window_candidates) window on the 3 held-out matches (269 candidates total):
  - segment duration, n_peaks (already in segments.json)                    -> no separation
  - spotter confidence from the cached per-frame probabilities (spot_probs.npz): mean prob over the
    segment, 90th percentile of prob over the segment, mean/min prob AT the peak frames             -> no
    separation (p90 is the least bad of these, but see below)
  - inter-segment time gap to the next candidate / to "last"                -> no clean separation
  - whether the OCR-inferred server is the same before/after the pair (the "service alternates only at
    a game boundary" rule the task suggested)                               -> 95% "same server" in BOTH
    classes (should-keep and should-drop), almost all ambiguous windows sit well inside a single game,
    so this signal's base rate is too close to 1 to be informative here, it essentially never fires
  - proximity to a decode_global "forced restart" / "field-corrected" hop (the plateaus the DP itself
    flags as suspect)                                                       -> 267/269 of the ambiguous
    candidates are NOT near any such flag: the decoder considers its OWN reconstruction fully confident
    exactly where the ambiguity actually lives, which is consistent with the task's framing (an
    OCR BLACKOUT through one whole point, not a decoding mistake) but means the decoder's internal
    diagnostics cannot be reused as an extra signal either
A combined logistic-regression classifier over all these features reaches an in-sample (optimistically
biased, same matches used to fit and evaluate) ROC-AUC of only 0.66, and a LEAVE-ONE-MATCH-OUT AUC of
0.47 on average across the 3 matches (0.48 / 0.32 / 0.60 individually), i.e. WORSE than a coin flip on
one of the three matches, and never comfortably better than chance on any of them. The per-match
logistic coefficients also flip sign between matches for the same feature, which is itself evidence of
overfitting noise rather than a real, transferable pattern. CONCLUSION: with the signals available here
(spotter probabilities as cached by spot_continuous.py, decode_global's own output, simple OCR-derived
server parity), there is NO reliable per-candidate way to tell apart a genuine missed point from a
genuine false positive inside an ambiguous window. This matches exactly what the task asked to check
for and report honestly if true.

Given that, `couple()` below exposes a `keep_mode` switch so the *practical* choice can still be made
explicitly instead of silently reproducing the old (demonstrably harmful) rule:
  - "last"            : old behaviour (couple_with_score.py / couple_with_score_global.py), keep only
                        the chronologically last candidate of an ambiguous window. Kept here ONLY for
                        apples-to-apples comparison; measured negative on all 3 held-out matches.
  - "all"             : never drop anyone inside an ambiguous window (equivalent to disabling this
                        component of the coupling: whatever "keep only last" would have removed is put
                        back). Mathematically the safe choice given the 66-85% error rate measured
                        above: dropping is wrong more often than it is right on every one of the 3
                        matches, so in EXPECTATION keeping everyone is the better bet without a working
                        per-candidate signal. Output is then (empirically, see report) identical to the
                        no-coupling baseline on all 3 matches, because nothing is ever dropped
                        elsewhere either, i.e. this mode admits the coupling idea does not work with
                        only a windowing/confidence signal, rather than pretending a fix exists.
  - "confidence"      : best-effort attempt, only keep a non-last candidate in an ambiguous window when
                        its confidence feature (n_peaks, or the 90th-percentile of the cached per-frame
                        spot probability over the segment if `--probs_cache` is given) is >= a tuned
                        threshold. Thresholds are match-dependent and were only validated by
                        leave-one-match-out cross-validation over 3 matches (see report): do not treat
                        this mode as validated, it is included for completeness and because the task
                        explicitly asked for it to be tried, not because it is recommended.

Usage: same CLI as couple_with_score_global.py, plus:
  --keep_mode {last,all,confidence}   (default: all, the one honestly supported by the evidence above)
  --confidence_feature {n_peaks,p90}  (only used by --keep_mode confidence)
  --keep_threshold FLOAT              (only used by --keep_mode confidence)
  --probs_cache PATH                  (out/<match>/cache/spot_probs.npz ; required for --confidence_feature p90)
"""
import argparse
import json
import os
import sys

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if os.path.join(_REPO, "scripts", "ocr") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "scripts", "ocr"))
from score_tracker import display_order, name_key, parse  # noqa: E402
from decode_global import track_global  # noqa: E402


def _confidence(s, feature, pmean):
    """Confidence feature of a candidate segment, used only by --keep_mode confidence."""
    if feature == "n_peaks":
        return s["n_peaks"]
    if feature == "p90":
        a, b = s["frame_start"], s["frame_end"]
        seg_probs = pmean[a:b + 1]
        return float(np.percentile(seg_probs, 90)) if len(seg_probs) else 0.0
    raise ValueError(feature)


def couple(segments, reads, names, fps, pad_end=0, order=None, max_window_candidates=4,
           keep_mode="all", confidence_feature="n_peaks", keep_threshold=0.0, pmean=None):
    """Same windowing as couple_with_score_global.couple() (track_global delimits the windows), but the
    in-window decision ("which candidate(s) of an ambiguous window to keep") is controlled by
    `keep_mode` instead of being hardcoded to "keep only the last". See module docstring for the
    (negative) evidence behind each mode and why "all" is the one actually recommended."""
    if order is None:
        order = display_order(reads, names)
    changes, track_info = track_global(reads, fps, names, order)
    return couple_from_changes(segments, changes, track_info, reads, names, fps, pad_end=pad_end,
                                order=order, max_window_candidates=max_window_candidates,
                                keep_mode=keep_mode, confidence_feature=confidence_feature,
                                keep_threshold=keep_threshold, pmean=pmean)


def couple_from_changes(segments, changes, track_info, reads, names, fps, pad_end=0, order=None,
                         max_window_candidates=4, keep_mode="all", confidence_feature="n_peaks",
                         keep_threshold=0.0, pmean=None):
    """Windowing-only half, taking an already-computed `changes`/`track_info` pair (memoized by the
    caller, e.g. to sweep keep_mode/keep_threshold without re-running the DP decoder)."""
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
    n_kept_by_confidence = 0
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
            continue
        # ambiguous window (2..max_window_candidates candidates, OCR-covered): this is where
        # couple_with_score(_global).py always kept only "last". Here the decision depends on keep_mode.
        last = max(cand, key=assoc)
        if keep_mode == "last":
            win_kept = [last]
        elif keep_mode == "all":
            win_kept = list(cand)
        elif keep_mode == "confidence":
            win_kept = [last]
            for s in cand:
                if s is last:
                    continue
                conf = _confidence(s, confidence_feature, pmean)
                if conf >= keep_threshold:
                    win_kept.append(s)
                    n_kept_by_confidence += 1
        else:
            raise ValueError(f"unknown keep_mode {keep_mode!r}")
        for s in win_kept:
            s["window_idx"], s["window_fallback"] = i, False
        kept.extend(win_kept)
        win_info.append(dict(lo=jbound(lo), hi=jbound(hi), n_candidates=len(cand), n_kept=len(win_kept),
                              fallback=False))
    kept.sort(key=lambda s: s["frame_start"])
    for i, s in enumerate(kept):
        s["idx"] = i
    info = dict(n_segments_in=len(segments), n_segments_out=len(kept), n_dropped=len(segments) - len(kept),
                n_windows=len(win_info), n_windows_filtered=sum(1 for w in win_info if w["n_candidates"] > 1 and not w["fallback"]),
                n_windows_fallback=sum(1 for w in win_info if w["fallback"]),
                n_windows_fallback_no_ocr=sum(1 for w in win_info if w.get("fallback_reason") == "no_ocr"),
                n_windows_fallback_too_many=sum(1 for w in win_info if w.get("fallback_reason") == "too_many"),
                n_windows_empty=sum(1 for w in win_info if w["n_candidates"] == 0),
                max_window_candidates=max_window_candidates, keep_mode=keep_mode,
                confidence_feature=confidence_feature if keep_mode == "confidence" else None,
                keep_threshold=keep_threshold if keep_mode == "confidence" else None,
                n_kept_by_confidence=n_kept_by_confidence if keep_mode == "confidence" else None,
                n_score_changes=len(changes), track_info=track_info, windows=win_info)
    return kept, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", required=True, help="segments.json written by spot_continuous.py")
    ap.add_argument("--ocr", required=True, help="OCR JSONL written by read_scoreboard_continuous.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--p1_name", required=True)
    ap.add_argument("--p2_name", required=True)
    ap.add_argument("--max_window_candidates", type=int, default=4)
    ap.add_argument("--keep_mode", choices=["last", "all", "confidence"], default="all",
                    help="see module docstring; 'all' is the one supported by the evidence gathered in "
                         "this session, 'last' reproduces the old (negative) behaviour for comparison, "
                         "'confidence' is the unvalidated best-effort attempt")
    ap.add_argument("--confidence_feature", choices=["n_peaks", "p90"], default="n_peaks")
    ap.add_argument("--keep_threshold", type=float, default=0.0)
    ap.add_argument("--probs_cache", default=None, help="out/<match>/cache/spot_probs.npz, required for --confidence_feature p90")
    a = ap.parse_args()
    seg = json.load(open(a.segments))
    reads = [json.loads(l) for l in open(a.ocr)]
    names = [name_key(a.p1_name), name_key(a.p2_name)]
    pmean = None
    if a.confidence_feature == "p90":
        if not a.probs_cache:
            ap.error("--confidence_feature p90 requires --probs_cache")
        pmean = np.load(a.probs_cache)["mean"]
    kept, info = couple(seg["segments"], reads, names, seg["fps"], seg.get("hp", {}).get("pad_end", 0),
                        max_window_candidates=a.max_window_candidates, keep_mode=a.keep_mode,
                        confidence_feature=a.confidence_feature, keep_threshold=a.keep_threshold, pmean=pmean)
    out = dict(seg)
    out["segments"] = kept
    out["coupling"] = info
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ("windows", "track_info")}, indent=1))


if __name__ == "__main__":
    main()
