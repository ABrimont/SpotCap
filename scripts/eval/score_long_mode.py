#!/usr/bin/env python3
"""Score the output(s) of eval_long_mode.py: F1_detect (+-2 frames), Edit / F1evt at G_high and G_mid
(+-1 frame) and winner accuracy, on the full test set, on the F3Set-labelled clips and on the clips
corrected in the v2 annotations. No GPU. Several output files (shards of one run) are merged.

Two winner accuracies are reported:
  winner      the winner pass of run_dynmem, whose prompt uses the ground-truth history (oracle memory);
  winner_seq  the same server-anchored rule applied to the shots predicted during the true sequential
              pass (generated history, predicted statistics), the deployment figure.

Usage:
  python scripts/eval/score_long_mode.py --test_json data/GT_TE_test_events_realigned.json \
      --train_json data/GT_TE_train_events_realigned.json --feat_cache feat_cache --out long_scores.json long_*.json
"""
import argparse
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
from transformers import AutoTokenizer

from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.f3set_metrics import compute_edit_and_f1evt, multihot_to_int
from spotcap.eval_tennis import (gt_events_kept, match_pairs, gt_winner_from_events, server_anchored_winner,
                                 is_single_serve_fault, _same_score, _match_id)
from spotcap.dataset_frames_tennis import parse_label

G_MID_DROP = {"approach", "in", "winner", "forced-err", "unforced-err"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="output file(s) of eval_long_mode.py")
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--elements", default=os.path.join(_REPO, "data", "elements.json"))
    ap.add_argument("--feat_cache", required=True)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    outputs, recs = [], {}
    for rp in A.results:
        outputs += json.load(open(rp))["outputs"]
        if os.path.exists(rp + ".winner_records.json"):
            recs.update({r["video"]: r for r in json.load(open(rp + ".winner_records.json"))})
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
    vocab = build_element_vocab(A.train_json, A.elements)
    ds = TennisFeatureCaptionDataset(A.test_json, A.feat_cache, tokenizer=tok, vocab=vocab, stride=1, max_frames=2048,
                                     cache_maxf=2048, dilate_len=2, max_text=128, text_mode="prompt_meta_memory",
                                     meta_fields=("names", "score"), memory_turns=4, dino_backbone="dinov2_vits14")
    C, e2i = ds.C, ds.elem2idx
    k_of = {c["video"]: k for k, c in enumerate(ds.clips)}
    drop = {e2i[n] for n in G_MID_DROP if n in e2i}

    def gt_seq(clip, kept, drop_idx):
        kept = np.asarray(kept)
        fine = np.zeros((len(kept), C), np.float32)
        for ev in clip.get("events", []):
            p = int(np.argmin(np.abs(kept - ev["frame"])))
            for t in parse_label(ev["label"]):
                if t in e2i and e2i[t] not in drop_idx:
                    fine[p, e2i[t]] = 1.0
        return np.array([multihot_to_int(r) for r in fine], dtype=np.int64)

    def pred_seq(pe, T, drop_idx):
        s = np.zeros(T, dtype=np.int64)
        for e in pe:
            row = np.zeros(C, dtype=int)
            for a in e["attrs"]:
                if a not in drop_idx:
                    row[a] = 1
            s[e["frame"]] = multihot_to_int(row)
        return s

    serve_state = {}

    def seq_winner(clip, pe):          # same rule as the winner pass, on the sequential pass's predicted shots
        pred = [(e["frame"], set(e["attrs"])) for e in pe]
        mp0 = clip.get("meta_prompt") or {}
        mid = _match_id(clip)
        st = serve_state.get(mid)
        sn = 2 if (st is not None and st["pending"] and _same_score(st["mp"], mp0)) else 1
        mp = dict(mp0, serve_num=sn)
        serve_state[mid] = {"pending": bool(is_single_serve_fault(pred) and sn == 1), "mp": mp}
        return server_anchored_winner(pred, mp)

    per = []
    # run_dynmem writes its outputs match by match in chronological order: seq_winner relies on it
    for o in outputs:
        k = k_of[o["video"]]
        clip = ds.clips[k]
        kept = ds._get(k)["kept_idxs"].tolist()
        T = len(kept)
        pe = [e for e in o["pred_events"] if e["frame"] < T]
        pred = sorted((e["frame"], frozenset(e["attrs"])) for e in pe)
        gt = gt_events_kept(clip, kept, e2i)
        tp = len(match_pairs(pred, gt, 2))
        r = recs.get(o["video"])
        wg_all = gt_winner_from_events(clip)
        ws = seq_winner(clip, pe)
        per.append(dict(video=o["video"], src=clip.get("spot_source"), lay=(clip.get("spot_info") or {}).get("v2_layer"),
                        tp=tp, fp=len(pred) - tp, fn=len(gt) - tp,
                        ph=pred_seq(pe, T, set()), gh=gt_seq(clip, kept, set()),
                        pm=pred_seq(pe, T, drop), gm=gt_seq(clip, kept, drop),
                        w_gt=wg_all if r else None, w_ok=bool(r and r["winner_pred"] == wg_all),
                        ws=ws, ws_gt=wg_all, ws_ok=bool(ws == wg_all), pred_frames=[int(kept[p]) for p, _ in pred]))

    def metrics(sel):
        s = [x for x in per if sel(x)]
        if not s:
            return dict(n_clips=0)
        tp = sum(x["tp"] for x in s)
        fp = sum(x["fp"] for x in s)
        fn = sum(x["fn"] for x in s)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, 1e-9)
        gh = compute_edit_and_f1evt([x["ph"] for x in s], [x["gh"] for x in s], delta=1)
        gm = compute_edit_and_f1evt([x["pm"] for x in s], [x["gm"] for x in s], delta=1)
        w = [x for x in s if x["w_gt"] is not None]
        w2 = [x for x in s if x["ws_gt"] is not None]
        return dict(n_clips=len(s),
                    f1_detect=dict(f1=100 * f, precision=100 * p, recall=100 * r, delta=2, tp=tp, fp=fp, fn=fn),
                    g_high=dict(edit=gh["edit"], f1_evt_pct=gh["f1_evt"] * 100),
                    g_mid=dict(edit=gm["edit"], f1_evt_pct=gm["f1_evt"] * 100),
                    winner=dict(n_gt=len(w), winner_acc=round(sum(x["w_ok"] for x in w) / max(len(w), 1), 4)),
                    winner_seq=dict(n_gt=len(w2), n_ok=sum(x["ws_ok"] for x in w2),
                                    winner_acc=round(sum(x["ws_ok"] for x in w2) / max(len(w2), 1), 4)))

    out = dict(source=A.results, test_json=A.test_json, n_outputs=len(per),
               full=metrics(lambda x: True), f3set=metrics(lambda x: x["src"] == "f3set"),
               v2_modified_clips=metrics(lambda x: bool(x["lay"])),
               per_clip=[dict(video=x["video"], spot_source=x["src"], v2_layer=x["lay"], tp=x["tp"], fp=x["fp"], fn=x["fn"],
                              pred_frames=x["pred_frames"], winner_seq_pred=x["ws"], winner_seq_gt=x["ws_gt"]) for x in per])
    json.dump(out, open(A.out, "w"), ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("n_outputs", "full", "f3set", "v2_modified_clips")}, indent=1))


if __name__ == "__main__":
    main()
