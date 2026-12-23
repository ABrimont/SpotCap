#!/usr/bin/env python3
"""Rule-based score tracker: from the dense OCR stream (read_scoreboard_continuous.py, 1 read/s) to a
score BEFORE / AFTER each detected point. No ground truth is used.

1. Sequential tracking. Starting from 0-0, an OCR reading is accepted only if it matches the current
   state, or a state reachable by winning ONE point (2 concordant readings within 8 s), or TWO points
   (3 readings). Aberrant readings (hidden score bug, graphics, flicker) are ignored, and a change is
   undone if the readings durably come back to the previous state. Tennis rules (games, sets,
   tie-break at 6-6, service alternation) are applied by `win()`.
   Display quirks handled (observed on the Tennis TV score bug of the validation match):
     - the "sets" field is unreliable (the bug lists the games of finished sets, not a counter)
       -> only games + points are compared, sets are derived from the rules ;
     - tie-break: the OCR returns tie-break points in the "games" column with points 0-0
       -> remapped to 6-6 + tie-break points.
2. Association with the point segments. Score BEFORE point i = tracker state at the last shot of the
   segment (frame_end - pad_end) ; score AFTER = state after the first score change seen between that
   shot and the last shot of the next segment (no change -> score unchanged: first-serve fault, let,
   replay or false positive). The point winner (`winner_ocr`) is the winner of that change.

Limits: assumes the video starts at 0-0 of the match, tie-break at 6-6 in every set, no match
tie-break, no "no-ad" scoring. Validated end to end on ONE unseen match (ATP Rome 2025 final: 132
score changes tracked, 128 of 168 detected segments with a score change, 1 change undone).

Usage (standalone):
  python scripts/ocr/score_tracker.py --ocr ocr.jsonl --segments segments.json --out points_with_score.json \
      --p1_name "Jannik Sinner" --p2_name "Carlos Alcaraz"
"""
import argparse
import collections
import copy
import json
import re
import unicodedata

PTS = ["0", "15", "30", "40"]
ZERO = (("0", "0"), ("0", "0"))


def strip_acc(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def name_key(full_name):
    """'Jannik Sinner' -> 'SINNER': the key used for a player in every score dictionary."""
    return strip_acc(full_name).split()[-1].upper()


def _is_player(displayed, key):
    """Does the name displayed on the score bug designate the player `key`? (3-letter prefix of a token)"""
    pref = key[:3]
    return any(t.startswith(pref) for t in re.split(r"[\s\-.]+", strip_acc(displayed).upper()) if t)


def infer_names(reads):
    """Most frequent (top name, bottom name) pair read on screen -> ('Top', 'Bottom') title-cased, or None."""
    c = collections.Counter((r["rows"][0][0], r["rows"][1][0]) for r in reads if r.get("rows") and len(r["rows"]) == 2
                            and r["rows"][0][0] and r["rows"][1][0])
    if not c:
        return None
    top, bottom = c.most_common(1)[0][0]
    return top.title(), bottom.title()


def display_order(reads, names):
    """(index of the player on the top row, index on the bottom row), by majority vote over the match
    (the row order of a score bug is constant during a match)."""
    c = collections.Counter()
    for r in reads:
        rows = r.get("rows")
        if not rows or len(rows) != 2:
            continue
        for order in ((0, 1), (1, 0)):
            if _is_player(rows[0][0], names[order[0]]) and _is_player(rows[1][0], names[order[1]]):
                c[order] += 1
    return c.most_common(1)[0][0] if c else (0, 1)


# ------------------------------------------------------------------ tennis rules ------------- #
def is_tb(S):
    return S["games"] == [6, 6]


def win(S, w):
    """State after player `w` (0/1) wins one point."""
    S = copy.deepcopy(S)
    o = 1 - w
    S["pts"][w] += 1
    if is_tb(S):
        if S["pts"][w] >= 7 and S["pts"][w] - S["pts"][o] >= 2:
            S["sets"][w] += 1
            S["games"] = [0, 0]
            S["pts"] = [0, 0]
            S["server"] = 1 - S["tb_first"]
            S["tb_first"] = None
            S["event"] = "set"
        else:
            tot = sum(S["pts"])
            S["server"] = S["tb_first"] if ((tot + 1) // 2) % 2 == 0 else 1 - S["tb_first"]
            S["event"] = "point"
        return S
    if S["pts"][w] >= 4 and S["pts"][w] - S["pts"][o] >= 2:
        S["games"][w] += 1
        S["pts"] = [0, 0]
        S["server"] = 1 - S["server"]
        S["event"] = "game"
        if (S["games"][w] >= 6 and S["games"][w] - S["games"][o] >= 2) or S["games"][w] == 7:
            S["sets"][w] += 1
            S["games"] = [0, 0]
            S["event"] = "set"
        elif S["games"] == [6, 6]:
            S["tb_first"] = S["server"]
    else:
        if S["pts"][0] >= 3 and S["pts"][0] == S["pts"][1]:
            S["pts"] = [3, 3]
        S["event"] = "point"
    return S


def disp_points(S):
    a, b = S["pts"]
    if is_tb(S):
        return [str(a), str(b)]
    if a >= 3 and b >= 3:
        return ["40", "40"] if a == b else (["AD", "40"] if a > b else ["40", "AD"])
    return [PTS[a], PTS[b]]


def keys(S):
    """(games, points) keys the OCR can produce for state S. Special case 0-0 0-0 (start of a set): it
    is also the most frequent aberrant reading (graphics), so the "sets" field must match as well."""
    g = tuple(str(x) for x in S["games"])
    p = tuple(disp_points(S))
    if (g, p) == ZERO:
        return {(g, p, tuple(str(x) for x in S["sets"]))}
    ks = {(g, p)}
    if is_tb(S) and (p, ("0", "0")) != ZERO:
        ks.add((p, ("0", "0")))          # tie-break points read in the games column
    return ks


def export(S, names):
    return {"server": names[S["server"]],
            "sets": {names[0]: str(S["sets"][0]), names[1]: str(S["sets"][1])},
            "games": {names[0]: str(S["games"][0]), names[1]: str(S["games"][1])},
            "points": dict(zip(names, disp_points(S)))}


def parse(r, names, order):
    """One OCR read -> (key, server index | None) in PLAYER order (names[0], names[1]), or None if the
    read is unusable (no score bug, or the two rows are not the two players in the expected order)."""
    rows = r.get("rows")
    if not rows or len(rows) != 2:
        return None
    if not (_is_player(rows[0][0], names[order[0]]) and _is_player(rows[1][0], names[order[1]])):
        return None
    pr = [None, None]
    pr[order[0]], pr[order[1]] = rows[0], rows[1]
    pt = lambda x: "AD" if x.upper() in ("A", "AD", "ADV") else x  # noqa: E731
    key = ((pr[0][2], pr[1][2]), (pt(pr[0][3]), pt(pr[1][3])))
    if key == ZERO:
        key = key + ((pr[0][1], pr[1][1]),)
    srv = 0 if (pr[0][4] and not pr[1][4]) else 1 if (pr[1][4] and not pr[0][4]) else None
    return key, srv


def track(reads, fps, names, order=None):
    """-> (score changes [{"frame", "winner", "state", "event", "double"}], tracking info)."""
    if order is None:
        order = display_order(reads, names)
    S = {"sets": [0, 0], "games": [0, 0], "pts": [0, 0], "server": None, "tb_first": None}
    changes = []
    hist = []                         # previous states (to undo a wrongly accepted change)
    n_undo = 0
    recent = collections.deque()      # (frame, key) of valid reads NOT matching the current state
    n_valid = n_match = n_srv = n_srv_ok = 0
    for r in reads:
        pr = parse(r, names, order)
        if pr is None:
            continue
        key, srv = pr
        f = r["frame"]
        n_valid += 1
        if S["server"] is None:
            if key in keys(S) and srv is not None:
                S["server"] = srv
            else:
                continue
        if key in keys(S):
            n_match += 1
            if srv is not None:
                n_srv += 1
                n_srv_ok += int(srv == S["server"])
            continue
        recent.append((f, key))
        while recent and f - recent[0][0] > 8 * fps:
            recent.popleft()
        cnt = sum(1 for _, k in recent if k == key)
        first = min(ff for ff, k in recent if k == key)
        done = False
        for w in (0, 1):
            S1 = win(S, w)
            if key in keys(S1) and cnt >= 2:
                changes.append({"frame": first, "winner": names[w], "state": export(S1, names), "event": S1["event"],
                                "double": False})
                hist.append(S)
                S = S1
                done = True
                break
        if not done and cnt >= 3:
            for w1 in (0, 1):
                for w2 in (0, 1):
                    S1 = win(S, w1)
                    S2 = win(S1, w2)
                    if key in keys(S2) and not done:
                        changes.append({"frame": first, "winner": names[w1], "state": export(S1, names),
                                        "event": S1["event"], "double": True})
                        changes.append({"frame": first, "winner": names[w2], "state": export(S2, names),
                                        "event": S2["event"], "double": True})
                        hist.append(S)
                        hist.append(S1)
                        S = S2
                        done = True
        if not done and hist and key in keys(hist[-1]) and cnt >= 3:
            # readings durably back to the PREVIOUS state: the last change was an aberrant reading
            S = hist.pop()
            changes.pop()
            n_undo += 1
            done = True
        if done:
            recent.clear()
            n_match += 1
    final = export(S, names) if S["server"] is not None else None
    info = {"n_reads": len(reads), "n_none": sum(1 for r in reads if not r.get("rows")), "n_valid": n_valid,
            "n_valid_coherent_with_tracker": n_match, "n_score_changes": len(changes),
            "n_double_steps": sum(c["double"] for c in changes) // 2,
            "server_star_agreement": [n_srv_ok, n_srv], "n_undone_changes": n_undo, "final_state": final,
            "display_order_top_bottom": [names[order[0]], names[order[1]]]}
    return changes, info


def score_per_point(reads, seg, names, decoder="legacy"):
    """reads: OCR stream ; seg: segments.json dict ; names: [key1, key2].
    decoder: "legacy" = track() (strict sequential state machine, default, historical behaviour) ;
             "global" = decode_global.track_global() (plateaus + DP, recovers from durable OCR deviations).
    -> dict with "ocr_tracking", "score_changes", "score_changes_without_segment", "points"."""
    fps = seg["fps"]
    S = seg["segments"]
    pad_end = seg["hp"]["pad_end"]
    order = display_order(reads, names)
    if decoder == "legacy":
        changes, info = track(reads, fps, names, order)
    elif decoder == "global":
        from decode_global import track_global      # lazy: decode_global itself imports this module
        changes, info = track_global(reads, fps, names, order)
        info["decoder"] = "global"
    else:
        raise ValueError(f"unknown score decoder {decoder!r} (expected 'legacy' or 'global')")
    # initial state (0-0): server = the one read on the first 0-0 reading
    first_srv = None
    for r in reads:
        pr = parse(r, names, order)
        if pr and pr[0] == ZERO + (("0", "0"),) and pr[1] is not None:
            first_srv = pr[1]
            break
    state0 = {"server": names[first_srv or 0], "sets": dict(zip(names, "00")), "games": dict(zip(names, "00")),
              "points": dict(zip(names, "00"))}
    first_read = next((r["frame"] for r in reads if parse(r, names, order)), None)

    def state_at(frame):
        st = state0
        for c in changes:
            if c["frame"] <= frame:
                st = c["state"]
        return st

    lastpk = [s["frame_end"] - pad_end for s in S]       # ~ last detected shot of each segment
    pts = []
    used = set()
    for i, s in enumerate(S):
        lo = lastpk[i]
        hi = lastpk[i + 1] if i + 1 < len(S) else 10 ** 12
        ch = [j for j, c in enumerate(changes) if lo < c["frame"] <= hi]
        before = state_at(lo) if (first_read is not None and lo >= first_read) else None
        p = {"idx": s["idx"], "frame_start": s["frame_start"], "frame_end": s["frame_end"], "n_peaks": s["n_peaks"],
             "score_before": before, "score_after": None, "score_changed": None, "winner_ocr": None,
             "ocr_event": None, "n_score_changes_until_next_segment": len(ch)}
        if before is not None:
            if ch:
                c = changes[ch[0]]
                used.add(ch[0])
                p.update(score_after=c["state"], score_changed=True, winner_ocr=c["winner"], ocr_event=c["event"],
                         frame_score_change_seen=c["frame"])
            else:
                p.update(score_after=before, score_changed=False)
        pts.append(p)
    missed = [c for j, c in enumerate(changes) if j not in used]
    info.update({"n_segments": len(S), "n_segments_with_score_change": sum(1 for p in pts if p["score_changed"]),
                 "n_segments_score_unchanged": sum(1 for p in pts if p["score_changed"] is False),
                 "n_segments_before_first_scoreboard": sum(1 for p in pts if p["score_before"] is None),
                 "n_score_changes_without_segment": len(missed)})
    return {"ocr_tracking": info, "score_changes": changes, "score_changes_without_segment": missed, "points": pts}


# ------------------------------------------------------------------ situation ---------------- #
def _pi(p):
    p = str(p).upper().strip()
    if p in ("A", "AD", "ADV"):
        return 4
    return {"0": 0, "15": 1, "30": 2, "40": 3}.get(p)


def situation(mp, p1k, p2k):
    """'break point' / 'set point' / 'deuce' / ... from a meta_prompt-like dict, with the vocabulary of
    meta_prompt['situation'] in the training annotations."""
    try:
        g1, g2 = int(mp["games"][p1k]), int(mp["games"][p2k])
    except Exception:
        return None
    srv_is_p1 = mp["server"] == mp["p1_name"]
    a, b = mp["points"][p1k], mp["points"][p2k]
    if g1 == 6 and g2 == 6:
        try:
            a, b = int(a), int(b)
        except Exception:
            return None
        if max(a, b) >= 6 and abs(a - b) >= 1:
            return "set point"
        return None
    a, b = _pi(a), _pi(b)
    if a is None or b is None:
        return None
    s, r = (a, b) if srv_is_p1 else (b, a)
    gs, gr = (g1, g2) if srv_is_p1 else (g2, g1)
    srv_gp = (s >= 3 and s > r)
    ret_gp = (r >= 3 and r > s)
    if srv_gp and s == 3 and gs >= 5 and gs > gr:   # training data: "set point" = SERVER's set point at 40-x only
        return "set point"
    if ret_gp:
        return "break point" if r == 3 else "advantage returner"
    if s == 3 and r == 3:
        return "deuce"
    if srv_gp:
        return "game point" if s == 3 else "advantage server"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p1_name", required=True)
    ap.add_argument("--p2_name", required=True)
    ap.add_argument("--decoder", choices=["legacy", "global"], default="legacy",
                    help="legacy: track() ; global: decode_global.track_global()")
    a = ap.parse_args()
    reads = [json.loads(l) for l in open(a.ocr)]
    seg = json.load(open(a.segments))
    out = score_per_point(reads, seg, [name_key(a.p1_name), name_key(a.p2_name)], decoder=a.decoder)
    out = {"video": seg.get("video"), "fps": seg["fps"], **out}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["ocr_tracking"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
