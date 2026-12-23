"""
Standalone eval from a checkpoint, reports BOTH spotting and captioning, with
batched + beam decoding (same code path as training-time eval).

  python eval_ckpt.py --ckpt <out_dir>/best --eval_batch_size 8 --num_beams 5
                      # add --cap_max N / --shot_max N to cap either eval
                      # --num_beams 1 -> greedy (fast). --no_cap -> spotting only.

Notes:
  * spotting + captioning come from ONE generate() per batch (spot_and_caption_batch).
  * static prefix / GT memory only (no sequential dynamic memory here).
"""
# --- SpotCap release: make the `spotcap` package importable without installing it.
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import json

import torch
from transformers import AutoTokenizer

from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.model_qwen import UnifiedTennisModel, resolve_proj
from spotcap.eval_tennis import run_eval
from spotcap.eval_dynmem_full import run_dynmem


def build_args():
    ap = argparse.ArgumentParser()
    root = _REPO
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_json", default=f"{root}/data/GT_TE_test_corrected.json")
    ap.add_argument("--train_json", default=f"{root}/data/GT_TE_train_corrected.json")
    ap.add_argument("--feat_cache", default=os.environ.get("SPOTCAP_FEAT_CACHE", f"{root}/feat_cache_gt_pool2560"))
    ap.add_argument("--elements", default=f"{root}/data/elements.json")
    ap.add_argument("--qwen", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--vis_dim", type=int, default=2560)
    ap.add_argument("--lora_r", type=int, default=256)
    ap.add_argument("--lora_alpha", type=int, default=512)
    ap.add_argument("--max_frames", type=int, default=450)
    ap.add_argument("--cache_maxf", type=int, default=2048)
    ap.add_argument("--dilate_len", type=int, default=2)
    ap.add_argument("--text_mode", default="prompt")
    ap.add_argument("--meta_fields", default="names,score,situation")
    ap.add_argument("--memory_turns", type=int, default=0)
    ap.add_argument("--dino_backbone", default="dinov2_vits14")
    ap.add_argument("--max_text", type=int, default=96)
    ap.add_argument("--eval_batch_size", type=int, default=8)
    ap.add_argument("--num_beams", type=int, default=5)
    ap.add_argument("--nms_window", type=int, default=2)
    ap.add_argument("--fg_thresh", type=float, default=0.5)
    ap.add_argument("--cap_max", type=int, default=None)
    ap.add_argument("--shot_max", type=int, default=None)
    ap.add_argument("--n_show", type=int, default=6)
    ap.add_argument("--no_cap", action="store_true", help="spotting only (skip caption eval)")
    ap.add_argument("--winner_from_spot", action="store_true",
                     help="Winner du prompt PREDIT depuis le spotting (server_anchored_winner) au lieu de la GT, "
                          "necessaire pour exercer le fix is_single_serve_fault/serve_num.")
    ap.add_argument("--winner_vote", action="store_true",
                     help="(25/10) vote majoritaire du cote du serveur par jeu de service (server_side_votes), "
                          "au lieu du cote predit isolement par clip, aucune GT, +2.5-2.7 pts de winner_acc "
                          "mesure sur 2 ckpts. Ignore si --winner_from_spot n'est pas passe.")
    ap.add_argument("--temporal_rope", action="store_true")
    ap.add_argument("--winner_clf", default=None,
                     help="(23/10, R2b) chemin d'une tete winner (spotcap/winner_clf.py) : remplace la regle "
                          "server_anchored_winner par un classifieur sur les etats caches du spotting, le "
                          "vainqueur reste PREDIT depuis la video. None = regle d'origine.")
    ap.add_argument("--dyn_eval", action="store_true",
                     help="Utilise run_dynmem (memoire/stats PREDITS, hist='pred') au lieu de "
                          "run_eval (memoire GT oracle), meme protocole que l'entrainement avec --dyn_eval.")
    ap.add_argument("--no_lt", action="store_true", help="stats='none' dans run_dynmem (ignore si pas --dyn_eval)")
    ap.add_argument("--dyn_gen_batch_size", type=int, default=4,
                     help="batching lockstep cross-matchs pour run_dynmem (cf. eval_dynmem_full.py)")
    ap.add_argument("--length_alpha", type=float, default=1.0,
                     help="(dyn_eval) normalisation de longueur du beam : score = sum_logprob / len**alpha. "
                          "alpha=1.0 = moyenne/token (neutre) ; alpha>1.0 favorise les sorties plus longues.")
    ap.add_argument("--rep_penalty", type=float, default=1.0, help="(dyn_eval) penalite de repetition, passee a run_dynmem.")
    ap.add_argument("--n_matches", type=int, default=0,
                     help="(dyn_eval) limite le nombre de matchs evalues, pour un test rapide (0 = tous).")
    ap.add_argument("--save_json", default=None,
                     help="(dyn_eval) sauvegarde immediate du resultat complet (outputs+metrics) en JSON, "
                          "AVANT l'affichage, pour ne rien perdre si le process meurt juste apres.")
    ap.add_argument("--conf_threshold", type=float, default=None,
                     help="(dyn_eval, 25/10 : enfin branche ici) confidence gating de run_dynmem : un point dont "
                          "gen_score (log-prob moyenne/token, <= 0) < seuil n'est PAS reinjecte dans S_t/L_t. "
                          "None = tout reinjecte (inchange). Ex. -0.20 (~10 %% des points sur le ckpt SHORT).")
    ap.add_argument("--mbr", default=None, choices=[None, "uniform", "soft"],
                     help="(dyn_eval, 25/10) reranking MBR des num_beams faisceaux (eval_dynmem_full.mbr_pick) "
                          "au lieu du meilleur score normalise. None = inchange.")
    ap.add_argument("--save_cands", action="store_true",
                     help="(dyn_eval, 25/10) ecrit tous les faisceaux (texte, score) dans outputs[i]['cands'] du JSON "
                          "sauvegarde, oracle / reranking hors-ligne. Ne change pas la selection.")
    ap.add_argument("--length_alpha_fault", type=float, default=None,
                     help="(dyn_eval, 25/10) length_alpha specifique aux clips dont le vainqueur PREDIT (passe A) est None "
                          "(faute de 1er service isolee, reference courte). None = length_alpha partout.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true",
                     help="(25/10) upcast le modele entier (base LLM + LoRA + tetes custom) en float32 apres "
                          "chargement, au lieu du bf16 par defaut, pour mesurer l'effet de la precision seule "
                          "sur la generation (pas d'entrainement, inference seulement).")
    return ap.parse_args()


def main():
    a = build_args()
    tok = AutoTokenizer.from_pretrained(a.qwen)
    vocab = build_element_vocab(a.train_json, a.elements)
    meta = tuple(a.meta_fields.split(",")) if a.meta_fields else ()

    ds = TennisFeatureCaptionDataset(
        a.test_json, feat_cache=a.feat_cache, tokenizer=tok, vocab=vocab,
        max_frames=a.max_frames, cache_maxf=a.cache_maxf, dilate_len=a.dilate_len,
        text_mode=a.text_mode, meta_fields=meta, memory_turns=a.memory_turns,
        dino_backbone=a.dino_backbone)

    proj, vis_dim = resolve_proj("auto", a.vis_dim, a.ckpt, who="eval_ckpt")
    model = UnifiedTennisModel(qwen_name=a.qwen, vis_dim=vis_dim, n_classes=len(vocab),
                               lora_r=a.lora_r, lora_alpha=a.lora_alpha, proj=proj).to(a.device)
    model.load(a.ckpt)
    if a.fp32:
        model.float()
        print("[eval] modele upcast en float32", flush=True)
    model.eval()

    print(f"[eval] {len(ds)} clips | batch={a.eval_batch_size} | beams={a.num_beams} "
          f"| caption={'off' if a.no_cap else 'on'} | mode={'dyn' if a.dyn_eval else 'oracle'}")

    if a.dyn_eval:
        ev = run_dynmem(model, ds, tok, a.device, num_beams=a.num_beams, nms_window=a.nms_window,
                         hist="pred", stats="none" if a.no_lt else "pred", n_matches=a.n_matches,
                         length_alpha=a.length_alpha, rep_penalty=a.rep_penalty,
                         temporal_rope=a.temporal_rope, winner_from_spot=a.winner_from_spot,
                         winner_batch_size=a.eval_batch_size, gen_batch_size=a.dyn_gen_batch_size,
                         winner_clf=a.winner_clf, winner_vote=a.winner_vote,
                         conf_threshold=a.conf_threshold, mbr=a.mbr, save_cands=a.save_cands,
                         length_alpha_fault=a.length_alpha_fault)
        # run_dynmem (contrairement a run_eval) ne s'imprime pas lui-meme, cf. eval_dynmem_full.main().
        # Sauvegarde IMMEDIATE (avant tout print/calcul supplementaire) pour ne rien perdre si le
        # process meurt juste apres (deja arrive 2x avec ce script : bug de print, puis OOM externe).
        save_path = a.save_json or os.path.join(
            _REPO, "logs", os.path.basename(os.path.normpath(a.ckpt).replace("/", "_")) + "_dyn_result.json")
        with open(save_path, "w") as f:
            json.dump({"ckpt": a.ckpt, "num_beams": a.num_beams, "memory_turns": a.memory_turns,
                       "text_mode": a.text_mode, "f3set_verified": ev["f3set_verified"],
                       "caption": ev["caption"], "winner_from_spot": ev.get("winner_from_spot"),
                       "conf_gating": ev.get("conf_gating"),
                       "mbr": a.mbr, "length_alpha": a.length_alpha, "length_alpha_fault": a.length_alpha_fault,
                       "rep_penalty": a.rep_penalty, "winner_vote": a.winner_vote,
                       "outputs": ev["outputs"]}, f, ensure_ascii=False)
        print(f"[dynmem] resultat sauvegarde -> {save_path}", flush=True)
        v = ev["f3set_verified"]
        print(f"[dynmem FINAL] ckpt={a.ckpt} beams={a.num_beams} n={len(ev['outputs'])} | "
              f"Edit={v['edit']:.2f} F1evt={v['f1_evt']:.2f}% | {ev['caption']}", flush=True)
    else:
        run_eval(model, ds, tok, device=a.device,
                 deltas=(2, 4), nms_window=a.nms_window, fg_thresh=a.fg_thresh,
                 shot_max=a.shot_max, cap_max=a.cap_max, max_new=a.max_text,
                 do_caption=not a.no_cap, eval_batch_size=a.eval_batch_size,
                 num_beams=a.num_beams, n_show=a.n_show,
                 temporal_rope=a.temporal_rope, winner_from_spot=a.winner_from_spot)


if __name__ == "__main__":
    main()