#!/usr/bin/env python3
"""Per-clip ("TE mode") spotting evaluation of a SpotCap checkpoint on pre-extracted features.

Each clip is evaluated on its own (no history): prompt = names + score + situation, spotting only.
Reported on the full test set, on the clips whose shot annotations are human F3Set labels
(`spot_source == "f3set"`) and on the clips corrected in the v2 annotations (`spot_info.v2_layer`):
  f1_detect        shot detection F1 (a predicted shot matches a GT shot within +-2 frames)
  g_mid  edit/f1   F3Set Edit score and event F1 (+-1 frame) after dropping the 5 shot-outcome
                   attributes (approach, in, winner, forced-err, unforced-err), the granularity
                   comparable to TennisExpert's published Edit score
  g_high edit/f1   same with the full 29-attribute vocabulary
  winner_acc       point winner deduced from the predicted shots (server-anchored rule), against
                   the winner deduced from the GT events

Usage:
  python scripts/eval/eval_te_mode.py --ckpt weights/ft_pt_spot_longmem \
      --test_json data/GT_TE_test_events_realigned.json --train_json data/GT_TE_train_events_realigned.json \
      --feat_cache feat_cache --out te_mode.json [--device cuda:0]
`--train_json` is only read to build the attribute vocabulary.
"""
import argparse
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
import torch
from transformers import AutoTokenizer

from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.model_qwen import UnifiedTennisModel, resolve_proj
from spotcap.f3set_metrics import compute_edit_and_f1evt, multihot_to_int
from spotcap.eval_tennis import (gt_events_kept, decode_pred_events, match_pairs, predict_winners_from_spot,
                                 restore_gt_winners, _nms_coarse_gate)
from spotcap.group_heads import decode_group_logits
from spotcap.dataset_frames_tennis import parse_label

G_MID_DROP = {"approach", "in", "winner", "forced-err", "unforced-err"}
BATCH, DELTA = 8, 2


def verified_pred_seq_masked(coarse_prob, group_logits, nms_window, C, drop_idx):
    coarse_pred = _nms_coarse_gate(coarse_prob, nms_window)
    T = len(coarse_pred)
    preds = np.zeros(T, dtype=np.int64)
    for p in range(T):
        pick = decode_group_logits({k: v[p] for k, v in group_logits.items()})
        row = np.zeros(C, dtype=int)
        for vi in pick:
            if vi not in drop_idx:
                row[vi] = 1
        preds[p] = multihot_to_int(row)
    return coarse_pred * preds


def verified_gt_seq_masked(clip, kept_idxs, elem2idx, C, drop_idx):
    kept = np.asarray(kept_idxs)
    fine = np.zeros((len(kept), C), np.float32)
    for ev in clip.get("events", []):
        p = int(np.argmin(np.abs(kept - ev["frame"])))
        for t in parse_label(ev["label"]):
            if t in elem2idx and elem2idx[t] not in drop_idx:
                fine[p, elem2idx[t]] = 1.0
    return np.array([multihot_to_int(r) for r in fine], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(_REPO, "weights", "ft_pt_spot_longmem"))
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--train_json", required=True, help="only used to build the attribute vocabulary")
    ap.add_argument("--elements", default=os.path.join(_REPO, "data", "elements.json"))
    ap.add_argument("--feat_cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    A = ap.parse_args()
    dev = A.device

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
    vocab = build_element_vocab(A.train_json, A.elements)
    ds = TennisFeatureCaptionDataset(A.test_json, feat_cache=A.feat_cache, tokenizer=tok, vocab=vocab, max_frames=450,
                                     cache_maxf=2048, dilate_len=2, text_mode="prompt",
                                     meta_fields=("names", "score", "situation"), memory_turns=0,
                                     dino_backbone="dinov2_vits14")
    base_ds = ds.dataset if hasattr(ds, "dataset") else ds
    indices = ds.indices if hasattr(ds, "indices") else list(range(len(ds)))
    C, elem2idx = base_ds.C, base_ds.elem2idx
    drop_idx = {elem2idx[n] for n in G_MID_DROP if n in elem2idx}
    proj, vis_dim = resolve_proj("auto", 2560, A.ckpt, who="eval_te_mode")
    model = UnifiedTennisModel(qwen_name="Qwen/Qwen3-4B-Base", vis_dim=vis_dim, n_classes=len(vocab), lora_r=256,
                               lora_alpha=512, proj=proj).to(dev)
    model.load(A.ckpt)
    model.eval()

    # winner pass over the whole test set (sequential per match: 1st / 2nd serve)
    records = []
    info = predict_winners_from_spot(model, ds, dev, nms_window=2, fg_thresh=0.5, batch_size=BATCH, records=records)
    restore_gt_winners(ds)
    assert len(records) == len(base_ds.clips)

    per = {}

    def prefix_for(idx):
        pre, post = base_ds.eval_prefix_ids(idx)
        return (torch.tensor(pre, dtype=torch.long) if pre else None,
                torch.tensor(post, dtype=torch.long) if isinstance(post, list) else post)

    with torch.no_grad():
        for s in range(0, len(indices), BATCH):
            batch_idx = indices[s:s + BATCH]
            items = [base_ds._get(idx) for idx in batch_idx]
            pp = [prefix_for(idx) for idx in batch_idx]
            pre_list = [p[0] for p in pp]
            if all(p is None for p in pre_list):
                pre_list = None
            outs = model.spot_batch([it["feature"] for it in items], [p[1] for p in pp], dev, pre_ids_list=pre_list)
            for bi, idx in enumerate(batch_idx):
                coarse_logits, group_logits = outs[bi]
                coarse_prob = torch.softmax(coarse_logits, dim=-1).cpu().numpy()
                gl = {k: v.cpu() for k, v in group_logits.items()}
                kept = items[bi]["kept_idxs"].tolist()
                clip = base_ds.clips[idx]
                pred = decode_pred_events(coarse_prob, gl, nms_window=2, fg_thresh=0.5)
                gt = gt_events_kept(clip, kept, elem2idx)
                tp = len(match_pairs(pred, gt, DELTA))
                per[idx] = dict(video=clip["video"], spot_source=clip.get("spot_source"),
                                v2_layer=(clip.get("spot_info") or {}).get("v2_layer"),
                                tp=tp, fp=len(pred) - tp, fn=len(gt) - tp, pred_pos=[int(kept[p]) for p, _ in pred],
                                ph=verified_pred_seq_masked(coarse_prob, gl, 2, C, set()),
                                gh=verified_gt_seq_masked(clip, kept, elem2idx, C, set()),
                                pm=verified_pred_seq_masked(coarse_prob, gl, 2, C, drop_idx),
                                gm=verified_gt_seq_masked(clip, kept, elem2idx, C, drop_idx))
            if (s // BATCH) % 100 == 0:
                print(f"  {min(s + BATCH, len(indices))}/{len(indices)}", flush=True)

    def metrics(sel):
        idxs = [i for i in indices if sel(base_ds.clips[i])]
        if not idxs:
            return dict(n_clips=0)
        tp = sum(per[i]["tp"] for i in idxs)
        fp = sum(per[i]["fp"] for i in idxs)
        fn = sum(per[i]["fn"] for i in idxs)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, 1e-9)
        gh = compute_edit_and_f1evt([per[i]["ph"] for i in idxs], [per[i]["gh"] for i in idxs], delta=1)
        gm = compute_edit_and_f1evt([per[i]["pm"] for i in idxs], [per[i]["gm"] for i in idxs], delta=1)
        rec = [records[i] for i in idxs if records[i]["winner_gt"] is not None]
        return dict(n_clips=len(idxs),
                    f1_detect=dict(f1=100 * f, precision=100 * p, recall=100 * r, delta=DELTA, tp=tp, fp=fp, fn=fn),
                    g_high=dict(edit=gh["edit"], f1_evt_pct=gh["f1_evt"] * 100),
                    g_mid=dict(edit=gm["edit"], f1_evt_pct=gm["f1_evt"] * 100),
                    winner=dict(n_gt=len(rec),
                                winner_acc=round(sum(bool(x["correct"]) for x in rec) / max(len(rec), 1), 4)))

    out = dict(ckpt=A.ckpt, test_json=A.test_json, feat_cache=A.feat_cache, winner_info_full=info,
               full=metrics(lambda c: True), f3set=metrics(lambda c: c.get("spot_source") == "f3set"),
               v2_modified_clips=metrics(lambda c: bool((c.get("spot_info") or {}).get("v2_layer"))),
               per_clip=[dict(video=per[i]["video"], spot_source=per[i]["spot_source"], v2_layer=per[i]["v2_layer"],
                              tp=per[i]["tp"], fp=per[i]["fp"], fn=per[i]["fn"], pred_frames=per[i]["pred_pos"],
                              winner_pred=records[i]["winner_pred"], winner_gt=records[i]["winner_gt"]) for i in indices])
    json.dump(out, open(A.out, "w"), ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("full", "f3set", "v2_modified_clips")}, indent=1))


if __name__ == "__main__":
    main()
