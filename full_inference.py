#!/usr/bin/env python3
"""Full pipeline: continuous match video -> points -> score per point -> shots + commentary per point.

  stage 1  segmentation   scripts/segmentation/spot_continuous.py
           SpotCap coarse_head in sliding windows (w512 / s256, mean) -> point segments.
           Per-frame encoder features of the whole video are cached and reused by stage 3.
  stage 2  score          scripts/ocr/read_scoreboard_continuous.py + scripts/ocr/score_tracker.py
           one scoreboard read per second (spotter + crop VLM) -> rule-based score tracker
           -> score before / after each point, point winner from the score difference.
  stage 3  SpotCap, sequential LONG-memory mode (deployment setting, no ground truth anywhere)
           same protocol as spotcap/eval_dynmem_full.run_dynmem with --hist pred --stats pred,
           text_mode=prompt_meta_memory_short_long, memory_turns=4, temporal RoPE, batch 1,
           invariant numerics, beam 5, length_alpha 1.15, but:
             - the "clips" are the segments of stage 1 ;
             - the score in the prompt (sets / games / points / server BEFORE the point) is the OCR one ;
             - `Winner:` = OCR score difference when usable, otherwise the server_anchored_winner rule
               on the predicted events (pass A), as in the standard evaluation ;
             - near / far player (needed by the cumulative stats L_t) = side of the predicted serve
               (pass A) + server read by the OCR ;
             - S_t = last 4 GENERATED captions, L_t = stats accumulated from PREDICTED events.
           run_dynmem itself is not called: it iterates over an annotated dataset and scores against
           references. This stage uses the same building blocks (build_prefix_dynmem,
           decode_pred_events, server_anchored_winner, update_stats_from_events, ...) in the same order.

Usage:
  python full_inference.py --video match.mp4 --out_dir out/match \
      --p1_name "Jannik Sinner" --p2_name "Carlos Alcaraz" \
      --tournament "Italian Open" --round Final --surface clay [--p1_hand RH --p2_hand RH] [--device cuda:0]

Outputs in --out_dir (a GPU stage is skipped if its output already exists ; --force recomputes):
  segments.json            stage 1 (+ cache/feats_all_fp16.npy, cache/spot_probs.npz)
  ocr_continuous.jsonl     stage 2a, raw scoreboard reads
  points_with_score.json   stage 2b, score before/after per point + tracker diagnostics
  results.json             final: one record per point (frames, score before/after, spotted events, caption)
  summary.txt              readable digest of results.json

Weights (see README, "Full pipeline"):
  weights/pt_4c/encoder.pt, weights/ft_pt_spot_longmem/  (stages 1 and 3)
  weights/ocr_scoreboard/                                     (stage 2)
  + Qwen/Qwen3-4B-Base, Qwen/Qwen3-VL-2B-Instruct and DINOv2 ViT-S/14, downloaded on first use.
The video is expected at ~25 fps (segmentation thresholds are in frames, see spot_continuous.py) and
to start before the first point of the match (the score tracker starts from 0-0).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_REPO = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO, os.path.join(_REPO, "scripts", "segmentation"), os.path.join(_REPO, "scripts", "ocr")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spot_continuous as seg_lib            # noqa: E402
import score_tracker as trk                  # noqa: E402

TEXT_MODE = "prompt_meta_memory_short_long"
META_FIELDS = ("names", "score")
MEMORY_TURNS = 4
REF_FPS = 25.0          # frame rate of the training clips (temporal RoPE positions are expressed at this rate)
MAX_FRAMES = 2048       # same cap as the training feature caches


# --------------------------------------------------------------------------------------------- #
# stage 3
# --------------------------------------------------------------------------------------------- #
def spotcap_long(P, feat_path, out_path, ckpt, device, num_beams=5, length_alpha=1.15, max_points=0):
    """P: points_with_score dict (match_meta, fps, video, points). Writes and returns the result dict."""
    from transformers import AutoTokenizer
    from spotcap.model_qwen import UnifiedTennisModel, resolve_proj
    from spotcap.text_modes import build_prefix_dynmem, build_long_term_stats_text_from_counts, render_rally
    from spotcap.eval_tennis import decode_pred_events, server_anchored_winner, is_single_serve_fault
    from spotcap.group_heads import update_stats_from_events, _same_score, NEAR_IDX, FAR_IDX, SERVE_IDX
    from spotcap.eval_dynmem_full import set_invariant_numerics

    set_invariant_numerics()
    meta, pts = P["match_meta"], P["points"]
    fps = float(P["fps"])
    p1, p2 = meta["p1_name"], meta["p2_name"]
    k1, k2 = trk.name_key(p1), trk.name_key(p2)
    full = {k1: p1, k2: p2}
    if max_points:
        pts = pts[:max_points]
    feats_all = np.load(feat_path, mmap_mode="r")

    tok = AutoTokenizer.from_pretrained(seg_lib.QWEN_NAME)
    vocab = json.load(open(seg_lib.DEFAULT_ELEMENTS))
    proj, vis_dim = resolve_proj("auto", 2560, ckpt, who="full_inference")
    model = UnifiedTennisModel(qwen_name=seg_lib.QWEN_NAME, vis_dim=vis_dim, n_classes=len(vocab),
                               lora_r=256, lora_alpha=512, proj=proj).to(device)
    model.load(ckpt)
    model.eval()
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    sep = tok.encode("\n", add_special_tokens=False)
    idx2tok = {v: k for k, v in vocab.items()}

    def enc_prefix(text):                       # = TennisFeatureCaptionDataset._encode_prefix
        e = tok.encode(text, add_special_tokens=False)
        return torch.tensor(bos + e[-2048:] + sep, dtype=torch.long)

    memory_caps, player_stats = [], {}
    pending_fault, prev_mp = False, None
    last_state = None                           # last known OCR score (carried over when a read is missing)
    near_name, far_name = None, None
    out_pts = []
    n_w = {"ocr": 0, "spot": 0, "none": 0}
    agree = [0, 0]
    res = None
    # Point(s) before the on-screen scoreboard is read for the first time have no score_before at all.
    # They are still necessarily within game 1 (0 games each), so the server is whoever serves that
    # first game, read it off the first point that DOES have an OCR score_before, rather than
    # defaulting blindly to p1. Falls back to p1 if OCR never locks on within game 1 (e.g. it is lost
    # mid-game-1 too, or the very first segment is itself the only point of the match).
    bootstrap_srv_key = None
    for pt0 in pts:
        sb = pt0.get("score_before")
        if sb is not None:
            if sb["games"][k1] == "0" and sb["games"][k2] == "0":
                bootstrap_srv_key = sb["server"]
            break
    T0 = time.time()
    for i, pt in enumerate(pts):
        fs, fe = pt["frame_start"], pt["frame_end"]
        feat = torch.from_numpy(np.ascontiguousarray(feats_all[fs:fe + 1]))[-MAX_FRAMES:]
        vtp = torch.arange(feat.shape[0], dtype=torch.float32) * (REF_FPS / fps)

        st, score_src = pt.get("score_before"), "ocr"
        if st is None:
            st, score_src = last_state, "carried_over"
        if st is None:
            default_srv = bootstrap_srv_key or k1
            score_src = "default_0-0_bootstrap" if bootstrap_srv_key else "default_0-0"
            st = {"server": default_srv, "sets": {k1: "0", k2: "0"}, "games": {k1: "0", k2: "0"},
                  "points": {k1: "0", k2: "0"}}
        last_state = pt.get("score_after") or st
        srv_key = st.get("server") or (prev_mp and trk.name_key(prev_mp["server"])) or k1
        mp = {"tournament": meta["tournament"], "round": meta["round"], "surface": meta["surface"],
              "p1_name": p1, "p1_hand": meta["p1_hand"], "p2_name": p2, "p2_hand": meta["p2_hand"],
              "server": full[srv_key],
              "sets": {k1: str(st["sets"][k1]), k2: str(st["sets"][k2])},
              "games": {k1: str(st["games"][k1]), k2: str(st["games"][k2])},
              "points": {k1: str(st["points"][k1]), k2: str(st["points"][k2])},
              "winner": None, "situation": None, "serve_num": None}
        mp["situation"] = trk.situation(mp, k1, k2)
        clip = {"meta_prompt": mp}
        stats_text = build_long_term_stats_text_from_counts(player_stats)

        # ---- pass A: spotting only (no Winner in the prompt) -> serve_num, server side, fallback winner
        prefA = build_prefix_dynmem(clip, TEXT_MODE, META_FIELDS, memory_caps, MEMORY_TURNS,
                                    predicted_stats_text=stats_text)
        with torch.no_grad():
            coarse, gl = model.spot_batch([feat], [enc_prefix(prefA)], device, vis_time_pos_list=[vtp])[0][:2]
        cp = torch.softmax(coarse, dim=-1).cpu().numpy()
        predA = decode_pred_events(cp, {k: v.cpu() for k, v in gl.items()}, 2)
        serve_num = 2 if (pending_fault and prev_mp is not None and _same_score(prev_mp, mp)) else 1
        mp["serve_num"] = serve_num
        ssf = is_single_serve_fault(predA)
        w_spot = server_anchored_winner(predA, mp)
        w_ocr = pt.get("winner_ocr")            # key of the winner, or None ; score_changed False -> no point played
        if w_ocr is not None:
            winner, w_src = w_ocr, "ocr"
        elif pt.get("score_changed") is False:
            winner, w_src = None, "ocr_score_unchanged"
        else:
            winner, w_src = w_spot, ("spot" if w_spot else "none")
        if w_ocr is not None and w_spot is not None:
            agree[0] += int(w_ocr == w_spot)
            agree[1] += 1
        n_w["ocr" if w_src == "ocr" else ("spot" if w_src == "spot" else "none")] += 1
        mp["winner"] = winner
        # near/far: side of the first predicted serve + OCR server (otherwise keep the previous assignment)
        side_src = "carried_over"
        for _, attrs in predA:
            if SERVE_IDX in attrs and (NEAR_IDX in attrs or FAR_IDX in attrs):
                other = p2 if mp["server"] == p1 else p1
                near_name, far_name = (mp["server"], other) if NEAR_IDX in attrs else (other, mp["server"])
                side_src = "predicted_serve"
                break
        if near_name is None:
            near_name, far_name, side_src = p1, p2, "default"

        # ---- pass B: spotting + caption (full prompt, with Winner)
        prefB = build_prefix_dynmem(clip, TEXT_MODE, META_FIELDS, memory_caps, MEMORY_TURNS,
                                    predicted_stats_text=stats_text)
        with torch.no_grad():
            out = model.spot_and_caption_batch([feat], [enc_prefix(prefB)], device, max_new=96, num_beams=num_beams,
                                               length_alpha=length_alpha, vis_time_pos_list=[vtp])[0]
        cp = torch.softmax(out["coarse_logits"], dim=-1).cpu().numpy()
        pred = decode_pred_events(cp, {k: v.cpu() for k, v in out["group_logits"].items()}, 2)
        hyp = tok.decode(out["gen"], skip_special_tokens=True).strip()

        # Segments detected BEFORE the score bug first appears (warm-up / pre-match): a caption is
        # generated for transparency but NOT fed back into S_t / L_t (no score on screen = not a point).
        in_memory = pt.get("score_before") is not None
        if in_memory:
            memory_caps.append({"caption": hyp, "meta_prompt": mp})
            update_stats_from_events(player_stats, [attrs for _, attrs in pred], near_name, far_name, serve_num=serve_num)
            pending_fault = bool(ssf and serve_num == 1)
            prev_mp = mp

        rec = {"idx": pt["idx"], "frame_start": fs, "frame_end": fe,
               "t_start": round(fs / fps, 2), "t_end": round(fe / fps, 2),
               "score_before_ocr": pt.get("score_before"), "score_after_ocr": pt.get("score_after"),
               "score_before_source": score_src,
               "score_in_prompt": {"server": mp["server"], "sets": mp["sets"], "games": mp["games"], "points": mp["points"]},
               "situation": mp["situation"], "serve_num_pred": serve_num,
               "winner_in_prompt": winner, "winner_source": w_src, "winner_ocr": w_ocr, "winner_spot": w_spot,
               "near_name": near_name, "far_name": far_name, "side_source": side_src,
               "injected_in_memory": in_memory, "caption": hyp, "gen_score": out.get("gen_score"),
               "pred_events": [{"frame": fs + int(p), "attrs": sorted(idx2tok[x] for x in at)} for p, at in pred],
               "rally_text": render_rally([at for _, at in pred], near_name, far_name),
               "L_t_before": stats_text, "n_S_t": prefB.count("[prev - "), "prompt": prefB}
        out_pts.append(rec)
        print(f"[{i + 1}/{len(pts)}] {rec['t_start']:.0f}s {mp['sets']} {mp['games']} {mp['points']} srv={srv_key} "
              f"W={winner}({w_src}) ev={len(pred)} | {hyp}", flush=True)
        if (i + 1) % 20 == 0 or i + 1 == len(pts):       # periodic atomic save
            res = {"match_meta": meta, "video": P["video"], "fps": fps, "ckpt": ckpt,
                   "protocol": {"text_mode": TEXT_MODE, "memory_turns": MEMORY_TURNS, "num_beams": num_beams,
                                "length_alpha": length_alpha, "temporal_rope": True, "hist": "pred", "stats": "pred"},
                   "winner_sources": n_w, "winner_ocr_vs_spot_agreement": {"agree": agree[0], "n": agree[1]},
                   "L_t_final": build_long_term_stats_text_from_counts(player_stats), "player_stats_final": player_stats,
                   "elapsed_s": round(time.time() - T0, 1), "points": out_pts}
            tmp = out_path + ".tmp"
            json.dump(res, open(tmp, "w"), ensure_ascii=False, indent=1)
            os.replace(tmp, out_path)
    print(f"[spotcap] {len(out_pts)} points in {time.time() - T0:.0f}s ; winner sources {n_w} ; OCR/spot agreement {agree}",
          flush=True)
    return res


def write_summary(res, dst):
    """Readable digest of results.json."""
    P = res["points"]

    def sc(s):
        if not s:
            return "(no score bug)"
        a, b = list(s["sets"])
        return (f"sets {s['sets'][a]}-{s['sets'][b]} | games {s['games'][a]}-{s['games'][b]} | "
                f"pts {s['points'][a]}-{s['points'][b]} | srv {s['server']}")

    L = [f"MATCH: {res['match_meta']}", f"video: {res['video']} (fps {res['fps']})", f"SpotCap ckpt: {res['ckpt']}",
         f"protocol: {res['protocol']}",
         f"{len(P)} detected segments ; winner sources: {res['winner_sources']} ; OCR winner vs spotting winner "
         f"(when both exist): {res['winner_ocr_vs_spot_agreement']}", f"final L_t: {res['L_t_final']}", ""]
    for p in P:
        t = p["t_start"]
        changed = p["score_after_ocr"] and p["score_after_ocr"] != p["score_before_ocr"]
        L.append(f"--- point {p['idx']:3d} | frames {p['frame_start']}-{p['frame_end']} | {int(t // 60)}:{t % 60:04.1f} | "
                 f"{'score changed' if changed else 'score UNCHANGED (1st-serve fault / let / replay / false positive)'}"
                 f"{'' if p['injected_in_memory'] else ' | NOT IN MEMORY (before first score bug)'}")
        L.append(f"    score before: {sc(p['score_before_ocr'])}")
        L.append(f"    score after : {sc(p['score_after_ocr'])}   winner={p['winner_in_prompt']} ({p['winner_source']} ; "
                 f"spot={p['winner_spot']})  situation={p['situation']}  serve #{p['serve_num_pred']}")
        L.append(f"    shots       : {p['rally_text'] or '(none)'}")
        L.append(f"    L_t before  : {p['L_t_before'] or '(empty)'}")
        L.append(f"    CAPTION (S_t={p['n_S_t']}): {p['caption']}")
    open(dst, "w").write("\n".join(L) + "\n")


# --------------------------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="continuous match video (~25 fps)")
    ap.add_argument("--out_dir", required=True, help="one directory per match")
    g = ap.add_argument_group("match metadata (goes into the prompt)")
    g.add_argument("--p1_name", help='e.g. "Jannik Sinner" ; default: surname read on the top row of the score bug')
    g.add_argument("--p2_name", help="default: surname read on the bottom row")
    g.add_argument("--p1_hand", default="RH", choices=["RH", "LH"])
    g.add_argument("--p2_hand", default="RH", choices=["RH", "LH"])
    g.add_argument("--tournament", default="Tournament")
    g.add_argument("--round", default="Match")
    g.add_argument("--surface", default="Hard")
    g = ap.add_argument_group("weights")
    g.add_argument("--encoder_ckpt", default=seg_lib.DEFAULT_ENCODER)
    g.add_argument("--ckpt", default=seg_lib.DEFAULT_HEADS, help="SpotCap checkpoint used for captioning (stage 3)")
    g.add_argument("--seg_ckpt", default=None, help="SpotCap checkpoint used for segmentation (default: --ckpt)")
    g.add_argument("--ocr_lora", default=None, help="default: weights/ocr_scoreboard")
    g.add_argument("--ocr_spotter", default=None, help="default: weights/ocr_scoreboard/spotter_best.pt")
    g = ap.add_argument_group("run")
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--ocr_interval_s", type=float, default=1.0)
    g.add_argument("--num_beams", type=int, default=5)
    g.add_argument("--length_alpha", type=float, default=1.15)
    g.add_argument("--score_decoder", choices=["legacy", "global"], default="legacy",
                   help="stage 2 score tracker: legacy = score_tracker.track (strict sequential state machine) ; "
                        "global = decode_global.track_global (plateaus + DP, recovers from durable OCR deviations)")
    g.add_argument("--max_points", type=int, default=0, help="caption only the first N points (debug)")
    g.add_argument("--stop_after", choices=["segmentation", "score"], default=None)
    g.add_argument("--force", action="store_true", help="recompute every stage even if its output exists")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    f_seg = os.path.join(a.out_dir, "segments.json")
    f_ocr = os.path.join(a.out_dir, "ocr_continuous.jsonl")
    f_pts = os.path.join(a.out_dir, "points_with_score.json")
    f_res = os.path.join(a.out_dir, "results.json")
    feat_path = os.path.join(a.out_dir, "cache", "feats_all_fp16.npy")
    if a.force:
        for f in (f_seg, f_ocr, f_pts, f_res, os.path.join(a.out_dir, "cache", "spot_probs.npz")):
            if os.path.exists(f):
                os.remove(f)

    # ---- stage 1: segmentation
    if os.path.exists(f_seg) and os.path.exists(feat_path):
        seg = json.load(open(f_seg))
        print(f"[1/3] segmentation: reusing {f_seg} ({len(seg['segments'])} points)", flush=True)
    else:
        print("[1/3] segmentation", flush=True)
        seg, feat_path = seg_lib.segment_video(a.video, a.out_dir, a.device, a.encoder_ckpt, a.seg_ckpt or a.ckpt)
    if a.stop_after == "segmentation":
        return

    # ---- stage 2: scoreboard OCR + score tracker
    if os.path.exists(f_ocr):
        reads = [json.loads(l) for l in open(f_ocr)]
        print(f"[2/3] scoreboard: reusing {f_ocr} ({len(reads)} reads)", flush=True)
    else:
        print("[2/3] scoreboard OCR", flush=True)
        import read_scoreboard_continuous as ocr
        import scoreboard_common as sbc
        reads, _ = ocr.read_video(a.video, f_ocr, fps=seg["fps"], interval_s=a.ocr_interval_s,
                                  lora=a.ocr_lora or sbc.DEFAULT_LORA, spotter=a.ocr_spotter or sbc.DEFAULT_SPOTTER,
                                  device=a.device)
    p1, p2 = a.p1_name, a.p2_name
    if not (p1 and p2):
        inferred = trk.infer_names(reads)
        if inferred is None:
            sys.exit("no score bug could be read and --p1_name/--p2_name were not given: cannot build the prompts")
        p1, p2 = p1 or inferred[0], p2 or inferred[1]
        print(f"[2/3] player names read on the score bug: {p1!r} / {p2!r}", flush=True)
    meta = {"tournament": a.tournament, "round": a.round, "surface": a.surface,
            "p1_name": p1, "p1_hand": a.p1_hand, "p2_name": p2, "p2_hand": a.p2_hand}
    P = {"video": a.video, "fps": seg["fps"], "match_meta": meta,
         **trk.score_per_point(reads, seg, [trk.name_key(p1), trk.name_key(p2)], decoder=a.score_decoder)}
    json.dump(P, open(f_pts, "w"), ensure_ascii=False, indent=1)
    print("[2/3] score tracker:", json.dumps(P["ocr_tracking"], ensure_ascii=False), flush=True)
    if a.stop_after == "score":
        return

    # ---- stage 3: SpotCap, sequential long-memory mode
    print("[3/3] SpotCap (long memory, sequential)", flush=True)
    if not P["points"]:
        sys.exit("no point detected: nothing to caption")
    n_expected = min(a.max_points, len(P["points"])) if a.max_points else len(P["points"])
    res = json.load(open(f_res)) if os.path.exists(f_res) else None
    if res is not None and len(res["points"]) == n_expected and res.get("ckpt") == a.ckpt:
        print(f"[3/3] reusing {f_res} ({n_expected} points)", flush=True)
    else:
        res = spotcap_long(P, feat_path, f_res, a.ckpt, a.device, a.num_beams, a.length_alpha, a.max_points)
    write_summary(res, os.path.join(a.out_dir, "summary.txt"))
    print(f"[done] {f_res}", flush=True)


if __name__ == "__main__":
    main()
