#!/usr/bin/env python3
"""
final_eval_beam5.py
====================
Éval finale rigoureuse d'un checkpoint SpotCap_MAJ (train_curriculum_te_qa.py) :
- SANS limite de frames (max_frames = cache_maxf, aucun clip tronqué)
- avec beam search (num_beams=5 par défaut) au lieu de greedy

Usage :
  python final_eval_beam5.py --ckpt runs/curriculum_te_nommfuser_noqa/best \
      --vis_dim 384 --dino_backbone dinov2_vits14 --num_beams 5
"""
# --- SpotCap release: make the `spotcap` package importable without installing it.
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import argparse
import torch
from transformers import AutoTokenizer

from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.model_qwen import UnifiedTennisModel, resolve_proj
from spotcap.eval_tennis import run_eval


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="dossier checkpoint (ex. runs/xxx/best)")
    p.add_argument("--qwen", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--vis_dim", type=int, default=2560)
    p.add_argument("--dino_backbone", default="dinov2_vits14")
    p.add_argument("--f3set_train_json", default=_os.path.join(_REPO, "data", "GT_TE_train_corrected.json"))
    p.add_argument("--elements", default=_os.path.join(_REPO, "data", "elements.json"))
    p.add_argument("--te_test_json", default=_os.path.join(_REPO, "data", "GT_TE_test_corrected.json"))
    p.add_argument("--te_feat_cache", default=_os.environ.get("SPOTCAP_FEAT_CACHE", _os.path.join(_REPO, "feat_cache_gt_pool2560")),
                   help="dossier de cache de features (relatif au cwd, cf. README)")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--dilate_len", type=int, default=2)
    p.add_argument("--max_text", type=int, default=128)
    p.add_argument("--text_mode", default="prompt_meta_memory")
    p.add_argument("--meta_fields", default="names,score")
    p.add_argument("--memory_turns", type=int, default=0)
    p.add_argument("--cache_maxf", type=int, default=2048)
    p.add_argument("--max_frames", type=int, default=2048,
                   help="== cache_maxf par défaut -> AUCUN clip tronqué")
    p.add_argument("--num_beams", type=int, default=5)
    p.add_argument("--eval_batch_size", type=int, default=8,
                   help="testé jusqu'à 8 sans OOM avec beam=5 + frames non plafonnées (marge large, ~11GB/24GB)")
    p.add_argument("--nms_window", type=int, default=2)
    p.add_argument("--lora_r", type=int, default=256)
    p.add_argument("--lora_alpha", type=int, default=512)
    p.add_argument("--temporal_rope", action="store_true",
                   help="requis pour les checkpoints entraînés avec --temporal_rope")
    p.add_argument("--oracle_winner", action="store_true",
                   help="garde le Winner GT dans le prompt (reference oracle). Par defaut (SpotCap_GT) le winner est PREDIT "
                        "depuis le spotting (passe 1, SERVER_ANCHORED, cf. eval_tennis.predict_winners_from_spot)")
    p.add_argument("--save_outputs", default=None,
                   help="chemin JSON où sauver toutes les prédictions/références (+ métriques)")
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(args.qwen)
    vocab = build_element_vocab(args.f3set_train_json, args.elements)
    print(f"[vocab] {len(vocab)} elements")
    meta_fields = tuple(args.meta_fields.split(",")) if args.meta_fields else ()

    ds_eval = TennisFeatureCaptionDataset(
        args.te_test_json, args.te_feat_cache, tokenizer=tokenizer, vocab=vocab,
        stride=args.stride, max_frames=args.max_frames, cache_maxf=args.cache_maxf,
        dilate_len=args.dilate_len, max_text=args.max_text, text_mode=args.text_mode,
        meta_fields=meta_fields, memory_turns=args.memory_turns,
        dino_backbone=args.dino_backbone)
    print(f"[data] test={len(ds_eval)} clips, max_frames={args.max_frames} (cache_maxf={args.cache_maxf})")

    proj, args.vis_dim = resolve_proj("auto", args.vis_dim, args.ckpt, who="final_eval")
    model = UnifiedTennisModel(
        qwen_name=args.qwen, vis_dim=args.vis_dim, n_classes=len(vocab), proj=proj,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha).to(device)
    model.load(args.ckpt)
    print(f"[model] chargé depuis {args.ckpt}")
    model.eval()

    wrec = []
    ev = run_eval(model, ds_eval, tokenizer, device=device,
                 deltas=(2, 4), nms_window=args.nms_window, do_caption=True,
                 eval_batch_size=args.eval_batch_size, num_beams=args.num_beams,
                 temporal_rope=args.temporal_rope, save_outputs_path=args.save_outputs,
                 winner_from_spot=not args.oracle_winner, winner_records=wrec)

    v = ev["f3set_verified"]
    c = ev["caption"]
    wi = ev.get("winner_from_spot") or {}
    if args.save_outputs:
        import json, os
        base = os.path.splitext(args.save_outputs)[0]
        json.dump({"args": vars(args), "f3set_verified": v, "caption": c, "winner": wi or None, "shots": ev.get("shots")},
                  open(base + "_metrics.json", "w"), indent=2)
        if wrec:
            json.dump({"ckpt": args.ckpt, "method": "server_anchored", "summary": wi, "clips": wrec},
                      open(base + "_winner_spot.json", "w"))
            print(f"[save] spotting brut + winner par clip -> {base}_winner_spot.json ({len(wrec)} clips)")
    if wi: print(f"[FINAL WINNER] acc={wi['winner_acc']:.4f} (n={wi['n_gt']}, prédits={wi['n_pred']}, acc sur prédits={wi['winner_acc_on_predicted']:.4f})")
    print(f"[FINAL] ckpt={args.ckpt} winner={'ORACLE(GT)' if args.oracle_winner else 'PREDICTED(server_anchored)'} "
          f"beams={args.num_beams} max_frames={args.max_frames} "
          f"rope={args.temporal_rope} | "
          f"Edit={v['edit']:.2f} F1evt={v['f1_evt']:.2f}% | "
          f"CIDEr={c.get('CIDEr', -1):.2f} BLEU4={c.get('BLEU4', -1):.2f} "
          f"ROUGE_L={c.get('ROUGE_L', -1):.2f} METEOR={c.get('METEOR', -1):.2f}")


if __name__ == "__main__":
    main()
