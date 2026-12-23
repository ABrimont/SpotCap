#!/usr/bin/env python3
"""Éval ZERO-SHOT d'un checkpoint de PRÉ-ENTRAÎNEMENT (encoder.pt + LoRA + custom_heads.pt), sans curriculum :
frames (mp4) -> DINOv2 + AttnPool -> Qwen3-4B (LoRA) ; spotting (Edit / F1evt F3Set vérifiés) + légende générée
depuis le prefix `--text_mode` (par défaut prompt_minimal : "professionally commentate this tennis point."),
BLEU-4 / METEOR / ROUGE-L / CIDEr vs la vraie légende, beam search, sur TOUS les clips de test (4 836), RoPE temporel.

  python scripts/eval/eval_pretrain_zeroshot.py --ckpt runs/pretrain_qa100_pool2560_len256/best \\
      --pool_dim 2560 --proj identity --num_beams 5 --save_outputs outputs/pretrain_qa100_pool2560_zeroshot.json
  python scripts/eval/eval_pretrain_zeroshot.py --ckpt runs/pretrain_qa100_pool2048_mlp_init/best --pool_dim 2048 --proj mlp ...
"""
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import os, json, time, argparse
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from spotcap.pretrain_e2e import FrameEncoder, _EvalFrames, _DictEval, load_ckpt_inplace
from spotcap.model_qwen import UnifiedTennisModel, resolve_proj
from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset
from spotcap.eval_tennis import run_eval, predict_winners_from_spot, restore_gt_winners


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="dossier best/ ou last/ d'un run pretrain_e2e")
    p.add_argument("--test_json", default=os.path.join(_REPO, "data", "GT_TE_test_corrected.json"))
    p.add_argument("--clips_root", default=os.environ.get("SPOTCAP_CLIPS_ROOT", "data/output_clips"))
    p.add_argument("--elements", default=os.path.join(_REPO, "data", "elements.json"))
    p.add_argument("--feat_cache", default=os.path.join(_REPO, "feat_cache_stub_test"), help="liste des clips de test (fichiers vides)")
    p.add_argument("--qwen", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--backbone", default="dinov2_vits14")
    p.add_argument("--pool_dim", type=int, default=2560)
    p.add_argument("--proj", default="auto", choices=["auto", "identity", "mlp"])
    p.add_argument("--lora_r", type=int, default=256); p.add_argument("--lora_alpha", type=int, default=512)
    p.add_argument("--text_mode", default="prompt_minimal")
    p.add_argument("--ref_fps", type=float, default=25.0)
    p.add_argument("--eval_max_frames", type=int, default=2048, help="clips entiers par défaut (aucune troncature)")
    p.add_argument("--eval_clips", type=int, default=0, help="0 = tous")
    p.add_argument("--eval_cap_clips", type=int, default=0, help="0 = légendes générées sur tous les clips")
    p.add_argument("--num_beams", type=int, default=5)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--eval_workers", type=int, default=6)
    p.add_argument("--nms_window", type=int, default=2)
    p.add_argument("--enc_chunk", type=int, default=128)
    p.add_argument("--no_rope", action="store_true")
    p.add_argument("--save_outputs", default=None)
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args(); device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.qwen)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    vocab_dict = json.load(open(args.elements))
    if isinstance(vocab_dict, list):
        vocab_dict = {t: i for i, t in enumerate(vocab_dict)}
    vocab_list = sorted(vocab_dict, key=lambda k: vocab_dict[k])
    base_eval = TennisFeatureCaptionDataset(args.test_json, args.feat_cache, tok, vocab_list,
                                            dino_backbone=args.backbone, text_mode=args.text_mode)
    args.proj, args.pool_dim = resolve_proj(args.proj, args.pool_dim, args.ckpt, who="zeroshot")
    encoder = FrameEncoder(args.backbone, args.pool_dim, chunk=args.enc_chunk, grad_ckpt=False).to(device)
    model = UnifiedTennisModel(qwen_name=args.qwen, vis_dim=args.pool_dim, n_classes=len(vocab_list),
                               lora_r=args.lora_r, lora_alpha=args.lora_alpha, proj=args.proj).to(device)
    load_ckpt_inplace(args.ckpt, encoder, model, device)
    encoder.eval(); model.eval()
    clips = base_eval.clips if not args.eval_clips else base_eval.clips[:args.eval_clips]
    dl = DataLoader(_EvalFrames(clips, args.clips_root, 224, args.eval_max_frames), batch_size=None, shuffle=False,
                    num_workers=args.eval_workers, prefetch_factor=2)
    feats, t0 = {}, time.time()
    for it in dl:
        if it["frames"] is None:
            feats[it["i"]] = torch.zeros(1, args.pool_dim, dtype=torch.float16); continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = encoder(it["frames"].to(device, non_blocking=True))
        feats[it["i"]] = f.half().cpu()
        if len(feats) % 500 == 0:
            print(f"[encode] {len(feats)}/{len(clips)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[encode] {len(feats)} clips encodés ({time.time()-t0:.0f}s)", flush=True)
    view = _DictEval(base_eval, feats, ref_fps=args.ref_fps); view.clips = clips
    # précision du vainqueur (SERVER_ANCHORED depuis le spotting, vs dernier event GT_TE), métrique explicite, full test
    wrec = []
    winfo = predict_winners_from_spot(model, view, device, nms_window=args.nms_window, batch_size=max(args.eval_batch_size, 4),
                                      temporal_rope=not args.no_rope, records=wrec)
    if args.save_outputs:   # prédictions de spotting BRUTES par clip (events décodés + winner SERVER_ANCHORED vs GT), pour audit
        wpath = os.path.splitext(args.save_outputs)[0] + "_winner_spot.json"
        os.makedirs(os.path.dirname(os.path.abspath(wpath)), exist_ok=True)
        json.dump({"ckpt": args.ckpt, "text_mode": args.text_mode, "method": "server_anchored", "summary": winfo,
                   "frame_note": "pred_events.frame = index de frame vidéo (clip entier, stride 1) ; gt_events = GT_TE",
                   "clips": wrec}, open(wpath, "w"))
        print(f"[save] spotting brut + winner par clip -> {wpath} ({len(wrec)} clips)", flush=True)
    restore_gt_winners(view)
    ev = run_eval(model, view, tok, device=device, deltas=(2, 4), nms_window=args.nms_window, do_caption=True,
                  cap_max=args.eval_cap_clips or None, eval_batch_size=args.eval_batch_size, num_beams=args.num_beams,
                  temporal_rope=not args.no_rope, save_outputs_path=args.save_outputs)
    v, c = ev["f3set_verified"], ev.get("caption", {})
    print(f"[ZERO-SHOT] ckpt={args.ckpt} proj={model.proj_kind} pool_dim={args.pool_dim} beams={args.num_beams} rope={not args.no_rope} "
          f"| n={len(clips)} full-length (max_frames={args.eval_max_frames}) | Edit={v['edit']:.2f} F1evt={v['f1_evt']:.2f}% | "
          f"CIDEr={c.get('CIDEr', -1):.2f} BLEU4={c.get('BLEU4', -1):.2f} ROUGE_L={c.get('ROUGE_L', -1):.2f} METEOR={c.get('METEOR', -1):.2f} | "
          f"WINNER acc={winfo['winner_acc']:.4f} (n={winfo['n_gt']}, prédits={winfo['n_pred']}, acc sur prédits={winfo['winner_acc_on_predicted']:.4f})", flush=True)
    if args.save_outputs:
        json.dump({"args": vars(args), "f3set_verified": v, "caption": c, "winner": winfo, "shots": ev.get("shots")},
                  open(os.path.splitext(args.save_outputs)[0] + "_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
