#!/usr/bin/env python3
"""Globally-consistent score decoder: alternative to score_tracker.track() designed to survive a
PERSISTENT single-field misread (typically the "games" column) that lasts tens of seconds, which the
strict sequential state machine in score_tracker.py cannot recover from (it only accepts a new OCR
reading if it is reachable from its current internal state in 1 or 2 points; a durable deviation of
more than 2 points leaves it permanently stuck).

Does NOT modify score_tracker.py: reuses its tennis-rule primitives (`win`, `keys`, `is_tb`,
`disp_points`, `export`, `name_key`, `display_order`, `infer_names`, `parse`) as the ground truth for
what a valid state transition is.

Pipeline
--------
1. Plateaus: run-length encode the dense (1 read/s) OCR stream into stable segments of identical
   (games, points) key, dropping segments shorter than `min_len` reads as transcription noise (a real
   score state is read dozens to hundreds of times before it changes; anything shorter is noise, not a
   missed point). Each surviving plateau has ONE majority key (itself possibly wrong on a single
   field, typically games), per the problem this module targets.
2. DP over plateaus (Viterbi-style, forward, with a bounded lookback window): decide which plateaus to
   RETAIN, and for each retained transition i<-j, find via BFS the SHORTEST sequence of point winners
   (using score_tracker.win) that reaches plateau i's key from plateau j's resolved state, allowing
   jumps of more than 2 points (as many as were really skipped), and allowing the "points" field alone
   to govern the match (ignoring an inconsistent "games" field) when that is the only way to reach a
   state that is validated by the plateaus that follow. This is what makes the decoding GLOBAL/
   retroactive rather than a greedy local accept/reject: a plateau's edge cost is cheap, so the DP will
   happily skip a short run of plateaus that do not fit ANY short point-path, and bridge over them, as
   long as what comes after reconnects. There is no artificial 1-2 point ceiling.
3. Backtrack the best-scoring path, replaying `win()` along each kept edge to emit one synthetic
   score-change event per real point crossed (timestamps are linearly interpolated across the gap
   between the two plateaus' reads, since the exact sub-second timing of points skipped over an
   outlier run is not observable).

Usage (drop-in with score_tracker.track):
    changes, info = decode_global.track_global(reads, fps, names)
"""
import collections
import copy
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import score_tracker as trk  # noqa: E402

INF = float("inf")


# --------------------------------------------------------------------------- plateaus ------------- #
def build_plateaus(reads, names, order, min_len=4):
    """Dense OCR stream -> list of plateaus {key,'frame_start','frame_end','n_reads','srv'}.
    `key` is exactly trk.parse()'s key: a (games, points) tuple, or (games, points, sets) at 0-0."""
    valid = []
    for r in reads:
        pr = trk.parse(r, names, order)
        if pr is None:
            continue
        key, srv = pr
        valid.append({"frame": r["frame"], "key": key, "srv": srv})

    raw_segs = []
    for v in valid:
        if raw_segs and raw_segs[-1]["key"] == v["key"]:
            raw_segs[-1]["reads"].append(v)
        else:
            raw_segs.append({"key": v["key"], "reads": [v]})

    kept = [s for s in raw_segs if len(s["reads"]) >= min_len]
    merged = []
    for s in kept:
        if merged and merged[-1]["key"] == s["key"]:
            merged[-1]["reads"].extend(s["reads"])
        else:
            merged.append({"key": s["key"], "reads": list(s["reads"])})

    plateaus = []
    for s in merged:
        frs = [x["frame"] for x in s["reads"]]
        srvs = [x["srv"] for x in s["reads"] if x["srv"] is not None]
        srv_maj = collections.Counter(srvs).most_common(1)[0][0] if srvs else None
        plateaus.append({"key": s["key"], "frame_start": frs[0], "frame_end": frs[-1],
                          "n_reads": len(frs), "srv": srv_maj})
    return plateaus, valid, len(raw_segs)


# --------------------------------------------------------------------------- state / BFS ----------- #
def state_sig(S):
    return (tuple(S["sets"]), tuple(S["games"]), tuple(S["pts"]), S["server"], S["tb_first"])


def field_match(S, tgames, tpoints, tsets=None):
    """How plateau target (tgames, tpoints[, tsets]) relates to candidate state S: 'exact' (both fields
    agree, including the tie-break "points shown in games column" OCR quirk), 'points_only' (only the
    points field agrees, the games field is the one assumed wrong), or None.
    Special case tgames==tpoints==0-0 (start of a set): per score_tracker.py's own comment, this exact
    reading is ALSO the most frequent aberrant/graphics reading, so when the OCR's "sets" field is
    available (it always is for this specific 2-tuple, by construction of score_tracker.parse) it MUST
    also agree with the candidate state's sets tally, or the reading is rejected outright (no
    points_only fallback either: a trivial points==(0,0) match is true at the start of EVERY game, so on
    its own it is not informative evidence of anything for this edge case)."""
    g = tuple(str(x) for x in S["games"])
    p = tuple(trk.disp_points(S))
    if tgames == ("0", "0") and tpoints == ("0", "0") and tsets is not None:
        cand_sets = tuple(str(x) for x in S["sets"])
        return "exact" if (g == tgames and p == tpoints and cand_sets == tsets) else None
    if g == tgames and p == tpoints:
        return "exact"
    if trk.is_tb(S) and tgames == p and tpoints == ("0", "0"):
        return "exact"
    if p == tpoints:
        return "points_only"
    return None


def bfs_reach(S0, target_key, k_max=50, cap_states=4000):
    """BFS forward from S0 via win(S,0)/win(S,1), level by level (so the first match found at a given
    depth is a MINIMAL-length point-path). Returns (exact, points_only), each either None or
    (k, winners_path, resulting_state)."""
    tgames, tpoints = target_key[0], target_key[1]
    tsets = target_key[2] if len(target_key) == 3 else None
    exact = points_only = None
    frontier = [(S0, [])]
    visited = {state_sig(S0)}
    n_states = 1
    for k in range(0, k_max + 1):
        for S, path in frontier:
            m = field_match(S, tgames, tpoints, tsets)
            if m == "exact" and exact is None:
                exact = (k, path, S)
            elif m == "points_only" and points_only is None:
                points_only = (k, path, S)
        if exact is not None:
            break
        if k == k_max or n_states >= cap_states:
            break
        nxt = []
        for S, path in frontier:
            for w in (0, 1):
                S1 = trk.win(S, w)
                sig = state_sig(S1)
                if sig in visited:
                    continue
                visited.add(sig)
                n_states += 1
                nxt.append((S1, path + [w]))
        frontier = nxt
        if not frontier:
            break
    return exact, points_only


# --------------------------------------------------------------------------- DP decoder ------------- #
def initial_state(plateaus, srv0=None):
    """Canonical 0-0 state, server resolved from the first plateau that literally reads 0-0/0-0 with a
    readable server star (fallback 0 if the match never shows one, which should not happen in practice)."""
    if srv0 is None:
        srv0 = 0
        for p in plateaus:
            g, pt = p["key"][0], p["key"][1]
            if g == ("0", "0") and pt == ("0", "0") and p["srv"] is not None:
                srv0 = p["srv"]
                break
    return {"sets": [0, 0], "games": [0, 0], "pts": [0, 0], "server": srv0, "tb_first": None}


MIN_SEC_PER_POINT = 3.0   # fastest physically plausible real tennis point (serve-ace-serve-ace back to back)
TIME_SLACK_POINTS = 5     # extra points of slack on top of the elapsed-time budget (OCR lag, measurement noise)


def time_budget_k(frame_gap, fps, k_max):
    """Max number of real points that could plausibly fit in `frame_gap` frames, capped at k_max.
    This is what actually fixes the catastrophic failure mode: without it, BFS will happily "explain"
    a brief (1-5s) OCR glitch as a multi-point or multi-game jump, because such a state IS reachable in
    principle given enough points, just not in the handful of seconds that elapsed. Rejecting
    temporally-implausible jumps is what forces the decoder to instead treat a short-lived deviant
    plateau as noise to skip, which is the actual fix for the score_tracker.py bug."""
    sec = max(0.0, frame_gap) / fps
    return max(1, min(k_max, int(sec // MIN_SEC_PER_POINT) + TIME_SLACK_POINTS))


def decode(plateaus, fps, k_max=50, lookback=30, c_hop=0.3, c_field=3.0, c_skip=0.1, srv0=None):
    """Viterbi-style forward DP over plateaus. Returns (path, diag) where `path` is the list of chosen
    (plateau_idx, winners, resulting_state, field_corrected) edges, in order, and `diag` has counters."""
    M = len(plateaus)
    S0 = initial_state(plateaus, srv0)

    RESTART_PENALTY = 5.0
    dp = [0.0] * M               # best score of the full chain ending with plateau i retained
    back = [None] * M            # (j, winners_or_None, resulting_state, corrected: False|True|'restart')
    state_at = [None] * M        # resolved canonical state for plateau i (ALWAYS set: see below)
    n_force_restart = 0

    # Every plateau i is guaranteed a resolved state_at[i]/back[i] by the end of this loop: first try
    # the lookback window with the normal k_max (cheap, usual case: a 1-point hop from i-1, or a short
    # skip over a handful of outlier plateaus); if that fails, retry bridging specifically from the
    # immediately preceding (always-resolved) plateau with a much larger k_max; if even that fails
    # (the target is not reachable by ANY finite point sequence, e.g. a truly incompatible region),
    # force a restart anchored on the plateau's own literal reading, continuing the chain from there
    # instead of leaving a permanent hole (that permanent-hole failure mode is exactly what this
    # decoder is meant to fix relative to score_tracker.track()).
    for i in range(M):
        tgt = plateaus[i]["key"]
        best_score, best_back = None, None
        lo = max(-1, i - lookback)
        for j in range(lo, i):
            Sj = S0 if j == -1 else state_at[j]
            base = 0.0 if j == -1 else dp[j]
            frame_gap = plateaus[i]["frame_start"] - (plateaus[j]["frame_end"] if j >= 0 else 0)
            eff_k_max = time_budget_k(frame_gap, fps, k_max)
            exact, points_only = bfs_reach(Sj, tgt, k_max=eff_k_max)
            n_skipped = i - j - 1
            # weight(i) is intentionally sub-linear in n_reads (sqrt): a short-lived noise plateau (a
            # handful of reads) must NOT be able to "outbid" the cost of a field-correction just because
            # it happens to have a few extra reads, only a plateau that is genuinely long-lived (the
            # real target scenario: tens of seconds to minutes of persistently wrong games field) should
            # make retaining-via-correction net positive. A clean exact hop is always cheap, so ordinary
            # single-point transitions are unaffected.
            w_i = plateaus[i]["n_reads"] ** 0.5
            if exact is not None:
                k, winners, Sres = exact
                cost = c_hop * max(k - 1, 0) + c_skip * n_skipped
                score = base + w_i - cost
                if best_score is None or score > best_score:
                    best_score, best_back = score, (j, winners, Sres, False)
            if points_only is not None:
                k, winners, Sres = points_only
                cost = c_hop * max(k - 1, 0) + c_skip * n_skipped + c_field
                score = base + w_i - cost
                if best_score is None or score > best_score:
                    best_score, best_back = score, (j, winners, Sres, True)

        if best_back is None and i > 0:
            # nothing in the lookback window: last-resort bridge from i-1 (always resolved) with a much
            # larger point budget, so a stretch longer than `lookback` of unusable plateaus cannot
            # permanently cut the chain (the original score_tracker failure mode).
            Sprev = state_at[i - 1]
            frame_gap = plateaus[i]["frame_start"] - plateaus[i - 1]["frame_end"]
            eff_k_max = time_budget_k(frame_gap, fps, max(k_max * 6, 300))
            exact, points_only = bfs_reach(Sprev, tgt, k_max=eff_k_max)
            w_i = plateaus[i]["n_reads"] ** 0.5
            if exact is not None:
                k, winners, Sres = exact
                best_score = dp[i - 1] + w_i - c_hop * max(k - 1, 0)
                best_back = (i - 1, winners, Sres, False)
            elif points_only is not None:
                k, winners, Sres = points_only
                best_score = dp[i - 1] + w_i - c_hop * max(k - 1, 0) - c_field
                best_back = (i - 1, winners, Sres, True)

        if best_back is None:
            # true dead end (or i == 0 and the very first plateau is not 0-0): force a restart anchored
            # on the plateau's own literal (games, points) reading. No point-path is known across this
            # jump, so no synthetic score-change events will be emitted for it, just a hard state
            # reset, clearly flagged in diagnostics.
            n_force_restart += 1
            g = [int(x) for x in tgt[0]]
            pstr = tgt[1]
            pt_map = {"0": 0, "15": 1, "30": 2, "40": 3}
            pts = [pt_map.get(x, 0) if x != "AD" else 3 for x in pstr]
            prev_sets = list(S0["sets"]) if i == 0 else list(state_at[i - 1]["sets"])
            Sres = {"sets": prev_sets, "games": g, "pts": pts,
                    "server": plateaus[i]["srv"] if plateaus[i]["srv"] is not None else 0, "tb_first": None}
            base = 0.0 if i == 0 else dp[i - 1]
            # same sub-linear weight as every other edge (it was linear here, which made a restart on a
            # >= 6-read ABERRANT plateau (e.g. a "0-0 0-0" graphics reading in the middle of a game)
            # more profitable than simply skipping it: seen on Fritz-Blanch, 3 spurious restarts).
            best_score = base + plateaus[i]["n_reads"] ** 0.5 - RESTART_PENALTY
            best_back = (i - 1 if i > 0 else -1, None, Sres, "restart")

        dp[i] = best_score
        back[i] = best_back
        state_at[i] = best_back[2]

    # Viterbi backtrack from the LAST plateau (we want one trajectory spanning the whole match, not
    # whichever mid-match plateau happens to score highest in isolation).
    chain = []
    i = M - 1
    while i != -1:
        j, winners, Sres, corrected = back[i]
        chain.append((i, winners, Sres, corrected))
        i = j
    chain.reverse()

    # Diagnostics reflect the FINAL backtracked chain only (not every restart tried during the forward
    # pass for plateaus that ended up bypassed by a better route, that count would overstate how often
    # the output trajectory actually had to give up on point-level continuity).
    diag = {"n_plateaus": M, "n_plateaus_retained": len(chain),
            "n_force_restart": sum(1 for _, _, _, c in chain if c == "restart"),
            "n_field_corrections": sum(1 for _, _, _, c in chain if c is True),
            "n_force_restart_attempts_total": n_force_restart}
    return chain, diag


# --------------------------------------------------------------------------- public API ------------- #
def track_global(reads, fps, names, order=None, min_len=4, k_max=50, lookback=30,
                  c_hop=0.3, c_field=3.0, c_skip=0.1, srv0=None):
    """Drop-in alternative to score_tracker.track(reads, fps, names, order).
    -> (changes [{"frame","winner","state","event","double"}], info dict).
    srv0: index of the player serving the first game (None = auto: star of the first literal 0-0 plateau,
    then flipped if the decoded trajectory disagrees with the majority of the server stars read by the OCR,
    the point winners do not depend on it, only the "server" field of the exported states)."""
    if order is None:
        order = trk.display_order(reads, names)
    plateaus, valid, n_raw_segs = build_plateaus(reads, names, order, min_len=min_len)
    path, diag = decode(plateaus, fps, k_max=k_max, lookback=lookback, c_hop=c_hop, c_field=c_field, c_skip=c_skip,
                        srv0=srv0)

    changes = []
    prev_S = initial_state(plateaus, srv0)
    prev_frame_end = valid[0]["frame"] if valid else 0
    n_double = 0
    for idx, winners, Sres, corrected in path:
        p = plateaus[idx]
        if winners is None:  # forced restart: no point-level winners known, emit nothing but resync.
            prev_S = Sres
            prev_frame_end = p["frame_end"]
            continue
        n = len(winners)
        f0, f1 = prev_frame_end, p["frame_start"]
        S = prev_S
        for k, w in enumerate(winners):
            frame = f0 + int(round((k + 1) * (f1 - f0) / (n + 1))) if n > 0 else f0
            S = trk.win(S, w)
            changes.append({"frame": frame, "winner": names[w], "state": trk.export(S, names),
                             "event": S["event"], "double": n > 1,
                             "plateau_idx": idx, "field_corrected": bool(corrected), "k_in_hop": n})
            if n > 1:
                n_double += 1
        prev_S = Sres if n == 0 else S  # Sres == S when winners fully replayed (same BFS target)
        prev_frame_end = p["frame_end"]

    final = trk.export(prev_S, names) if prev_S.get("server") is not None else None
    # coherence diagnostic: replay final reconstructed trajectory, check how many VALID reads agree
    # with the trajectory's state at their own timestamp (same spirit as score_tracker's n_valid_coherent).
    events = sorted(changes, key=lambda c: c["frame"])

    def state_at_frame(f):
        st = None
        for c in events:
            if c["frame"] <= f:
                st = c["state"]
            else:
                break
        return st

    n_match = n_srv = n_srv_ok = 0
    for v in valid:
        st = state_at_frame(v["frame"])
        if st is None:
            continue
        if v["srv"] is not None:
            n_srv += 1
            n_srv_ok += int(names[v["srv"]] == st["server"])
        g_ok = tuple(st["games"][n] for n in names) == v["key"][0]
        p_ok = tuple(st["points"][n] for n in names) == v["key"][1]
        tb_remap = (tuple(st["points"][n] for n in names) == v["key"][0] and v["key"][1] == ("0", "0"))
        if (g_ok and p_ok) or tb_remap:
            n_match += 1

    if srv0 is None and 2 * n_srv_ok < n_srv:
        # the first-game server was taken from a 0-0 plateau of a LATER set (opening 0-0 never read >= min_len
        # times) or from a wrong star: the whole trajectory has the server inverted -> redo with the other one.
        changes, info = track_global(reads, fps, names, order, min_len=min_len, k_max=k_max, lookback=lookback,
                                     c_hop=c_hop, c_field=c_field, c_skip=c_skip,
                                     srv0=1 - initial_state(plateaus)["server"])
        info["first_server_flipped_by_star_vote"] = True
        return changes, info
    info = {"n_reads": len(reads), "n_none": sum(1 for r in reads if not r.get("rows")), "n_valid": len(valid),
            "n_valid_coherent_with_tracker": n_match, "n_score_changes": len(changes),
            "n_double_steps": n_double, "server_star_agreement": [n_srv_ok, n_srv], "final_state": final,
            "display_order_top_bottom": [names[order[0]], names[order[1]]],
            "n_raw_segments": n_raw_segs, "n_plateaus": diag["n_plateaus"],
            "n_plateaus_retained": diag["n_plateaus_retained"], "n_force_restart": diag["n_force_restart"],
            "n_field_corrections": diag["n_field_corrections"]}
    return changes, info
