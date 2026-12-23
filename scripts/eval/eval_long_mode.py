#!/usr/bin/env python3
"""Sequential long-memory ("LONG mode") evaluation: the deployment setting of the production model.

Matches are processed point by point; the prompt of point t holds the score, the captions GENERATED
for points t-4..t-1 (S_t) and match statistics accumulated from the shots PREDICTED so far (L_t).
Protocol: text_mode=prompt_meta_memory_short_long, memory_turns=4, hist=pred, stats=pred, temporal
RoPE, batch 1 with invariant numerics, length_alpha=1.15, point winner from the predicted shots.
It calls spotcap.eval_dynmem_full.run_dynmem unchanged.

(`scripts/eval/eval_dynmem_full.py` builds its dataset with text_mode=prompt_meta_memory, which
leaves L_t out of the prompt; use this script for the long-memory checkpoint.)

Usage:
  python scripts/eval/eval_long_mode.py --ckpt weights/ft_pt_spot_longmem \
      --test_json data/GT_TE_test_events_realigned.json --train_json data/GT_TE_train_events_realigned.json \
      --feat_cache feat_cache --out long.json [--num_beams 1] [--shard 0/2]
  python scripts/eval/score_long_mode.py --test_json data/GT_TE_test_events_realigned.json \
      --train_json data/GT_TE_train_events_realigned.json --feat_cache feat_cache --out long_scores.json long*.json

--num_beams 5 is the captioning reference setting; --num_beams 1 (greedy) is about 3x faster and is
the setting of the spotting numbers reported in the README. --shard i/n keeps every n-th match
(matches are independent), to spread one evaluation over several GPUs: run one process per shard
with CUDA_VISIBLE_DEVICES set, then give all the outputs to score_long_mode.py.
Besides `--out`, `<out>.winner_records.json` (per-clip winner of the winner pass) is written.
"""
import argparse
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch
from transformers import AutoTokenizer

import spotcap.eval_tennis as ET
from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.model_qwen import UnifiedTennisModel, resolve_proj
from spotcap.eval_dynmem_full import run_dynmem, set_invariant_numerics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(_REPO, "weights", "ft_pt_spot_longmem"))
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--train_json", required=True, help="only used to build the attribute vocabulary")
    ap.add_argument("--elements", default=os.path.join(_REPO, "data", "elements.json"))
    ap.add_argument("--feat_cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_beams", type=int, default=5)
    ap.add_argument("--n_matches", type=int, default=0, help="0 = every match")
    ap.add_argument("--shard", default=None, help="i/n: keep the matches whose rank modulo n is i")
    ap.add_argument("--oracle_winner", action="store_true",
                    help="put the ground-truth point winner (meta_prompt.winner) in the prompt instead of the "
                         "winner predicted from the spotted shots: for matches that are already finished and "
                         "whose point winners are known")
    ap.add_argument("--winner_rules", action="store_true",
                    help="inference-time rules of the winner pass used for the paper's numbers: vote of the "
                         "server's side over each service game + clean-up of the predicted shots "
                         "(same-side merge 12 frames, phantom first shot, single most confident winner, side pairing)")
    A = ap.parse_args()
    device = "cuda"
    set_invariant_numerics()

    test_json = A.test_json
    if A.shard:
        i, n = (int(x) for x in A.shard.split("/"))
        clips = json.load(open(A.test_json))
        mids = sorted({ET._match_id(c) for c in clips})
        keep = {m for k, m in enumerate(mids) if k % n == i}
        test_json = A.out + ".shard_input.json"
        json.dump([c for c in clips if ET._match_id(c) in keep], open(test_json, "w"), ensure_ascii=False)
        print(f"[shard {A.shard}] {len(keep)}/{len(mids)} matches", flush=True)

    # keep the per-clip records of the winner pass (winner accuracy per subset in score_long_mode.py)
    _orig, _rec = ET.predict_winners_from_spot, []

    def _wrapped(*a, **k):
        k["records"] = _rec
        info = _orig(*a, **k)
        json.dump([{kk: r[kk] for kk in ("video", "spot_source", "winner_pred", "winner_gt", "correct", "pred_events")}
                   for r in _rec], open(A.out + ".winner_records.json", "w"), ensure_ascii=False)
        return info
    ET.predict_winners_from_spot = _wrapped

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base")
    vocab = build_element_vocab(A.train_json, A.elements)
    ds = TennisFeatureCaptionDataset(test_json, A.feat_cache, tokenizer=tok, vocab=vocab, stride=1, max_frames=2048,
                                     cache_maxf=2048, dilate_len=2, max_text=128,
                                     text_mode="prompt_meta_memory_short_long", meta_fields=("names", "score"),
                                     memory_turns=4, dino_backbone="dinov2_vits14")
    print(f"[data] {len(ds.clips)} clips | text_mode={ds.text_mode} memory=4 stats=pred hist=pred bs=1", flush=True)
    proj, vis_dim = resolve_proj("auto", 2560, A.ckpt, who="eval_long_mode")
    model = UnifiedTennisModel(qwen_name="Qwen/Qwen3-4B-Base", vis_dim=vis_dim, n_classes=len(vocab), proj=proj,
                               lora_r=256, lora_alpha=512).to(device)
    model.load(A.ckpt)
    model.eval()
    res = run_dynmem(model, ds, tok, device, num_beams=A.num_beams, nms_window=2, hist="pred", stats="pred",
                     n_matches=A.n_matches, length_alpha=1.15, rep_penalty=1.0, temporal_rope=True, conf_threshold=None,
                     gen_batch_size=1, winner_from_spot=not A.oracle_winner, winner_batch_size=1,
                     winner_vote=A.winner_rules,
                     postproc=dict(sameside_merge_window=12, phantom_min_gap=20, winner_mostconf=True,
                                   side_pair_margin=4.0) if A.winner_rules else None,
                     live_out=A.out + ".live.json", live_every=200)
    json.dump({"outputs": res["outputs"],
               "metrics": {**res["f3set_verified"], **{k: float(v) for k, v in res["caption"].items()}},
               "winner_from_spot": res.get("winner_from_spot"),
               "protocol": dict(text_mode=ds.text_mode, memory_turns=4, hist="pred", stats="pred", num_beams=A.num_beams,
                                length_alpha=1.15, invariant=True, temporal_rope=True, winner_rules=A.winner_rules, oracle_winner=A.oracle_winner, test_json=A.test_json,
                                shard=A.shard, feat_cache=A.feat_cache, ckpt=A.ckpt)},
              open(A.out, "w"), ensure_ascii=False)
    v = res["f3set_verified"]
    print(f"[FINAL] n={len(res['outputs'])} | Edit(G_high)={v['edit']:.2f} F1evt={v['f1_evt']:.2f}% | "
          f"{ {k: round(float(x), 2) for k, x in res['caption'].items()} } | winner={res.get('winner_from_spot')}", flush=True)


if __name__ == "__main__":
    main()
