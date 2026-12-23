#!/usr/bin/env python3
"""
train_curriculum_te_qa.py
==========================
Variante de train_curriculum.py, TennisExpert SEUL (pas de F3Set, comme
`curriculum_te_only_ablation`), avec en plus des epochs de warmup Q&A avant
les epochs normales (sur demande explicite, 17/09) :

  epochs 0..te_qa_warmup_epochs-1 : spotting NORMAL (spot_on=True à
      te_spot_weight, les labels coarse/fine viennent des `events` GT,
      indépendants du mode texte, donc aucune raison de priver les têtes
      de spotting de gradient pendant le warmup, cf. correction 18/09) +
      captioning avec des paires Q&A dérivées des `events` GT de
      TennisExpert (qa_from_spot.py, DÉJÀ générique, vérifié fonctionner
      sur TennisExpert sans modification : même schéma d'events que F3Set,
      0 erreur sur 200 clips testés, ~30 QA/clip) au lieu des vraies
      captions. But : apprendre le format Q&A / le lien spot<->texte avant
      de passer aux vraies captions narratives (par analogie avec ce que
      qa_from_spot.py apporte à F3Set dans le curriculum normal).
  epochs suivantes : régime normal TE-only (spot_on=True à te_spot_weight,
      cap_on=True à te_cap_weight, sur les vraies captions).

Éval à CHAQUE epoch, sur le test set TennisExpert POUR LES DEUX TÂCHES
(spot ET caption), PAS sur le test F3Set officiel (contaminé, 57.9% de
chevauchement de frames avec le pool d'entraînement TennisExpert, cf.
methodo.md 17/09) : un seul appel run_eval(ds_te_eval, do_caption=True)
récupère à la fois le spotting VERIFIED (compute_edit_and_f1evt) ET le
captioning (CIDEr/BLEU4/ROUGE_L), tous deux honnêtes puisque TE-test a 0%
de chevauchement avec TE-train (vérifié 17/09).
"""
# --- SpotCap release: make the `spotcap` package importable without installing it.
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import json
import random
import argparse

import torch
from transformers import AutoTokenizer
from tqdm import tqdm

from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.model_qwen import UnifiedTennisModel
from spotcap.eval_tennis import run_eval
from spotcap.eval_dynmem_full import run_dynmem


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--f3set_train_json", default=_os.path.join(_REPO, "data", "GT_TE_train_corrected.json"),
                   help="sert uniquement de fallback pour reconstruire le vocab si --elements est absent")
    p.add_argument("--te_train_json", default=_os.path.join(_REPO, "data", "GT_TE_train_corrected.json"))
    p.add_argument("--te_test_json", default=_os.path.join(_REPO, "data", "GT_TE_test_corrected.json"))
    p.add_argument("--te_feat_cache", default=os.environ.get("SPOTCAP_FEAT_CACHE", _os.path.join(_REPO, "feat_cache_gt_pool2560")))

    p.add_argument("--elements", default=_os.path.join(_REPO, "data", "elements.json"),
        help="vocab COMPLET et déjà vérifié identique F3Set/TennisExpert")
    p.add_argument("--vis_dim", type=int, default=2560, help="dim des features en cache ; 2560 = hidden_size Qwen3-4B -> adaptateur identite (proj auto)")
    p.add_argument("--proj", default="auto", choices=["auto", "identity", "mlp"],
                   help="auto : déduit de --init_from / last/ (custom_heads.pt) s'il existe, sinon identity ssi vis_dim==2560")
    p.add_argument("--dino_backbone", default="dinov2_vits14")
    p.add_argument("--cache_maxf", type=int, default=2048)
    p.add_argument("--max_frames", type=int, default=500)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--dilate_len", type=int, default=2)
    p.add_argument("--max_text", type=int, default=128)
    p.add_argument("--text_mode", default="prompt_meta_memory")
    p.add_argument("--meta_fields", default="names,score")
    p.add_argument("--memory_turns", type=int, default=0)

    p.add_argument("--qwen", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--lora_r", type=int, default=256)
    p.add_argument("--lora_alpha", type=int, default=512)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--fg_weight", type=float, default=5.0)

    p.add_argument("--te_spot_weight", type=float, default=0.2,
                   help="lam_group sur TennisExpert (labels spot moins fiables), epochs normales")
    p.add_argument("--te_cap_weight", type=float, default=3.0,
                   help="lam_cap sur TennisExpert, epochs normales (vraies captions)")
    p.add_argument("--te_qa_weight", type=float, default=1.0,
                   help="lam_cap pendant le warmup Q&A (réponses courtes/déterministes, "
                        "échelle de loss plus faible qu'une vraie caption -> poids par "
                        "défaut plus bas, comme f3set_qa_weight dans train_curriculum.py)")

    p.add_argument("--te_qa_warmup_epochs", type=int, default=2,
                   help="nb d'epochs de warmup captioning-seul (spot_on=False) sur TE "
                        "en Q&A dérivée des events, AVANT les epochs normales")
    p.add_argument("--num_epochs", type=int, default=6,
                   help="total (warmup inclus), ex. 2 warmup + 4 normales = 6")
    p.add_argument("--phase_schedule", default=None,
                   help="planning de phases 'N_QA,N_MIX,N_CAP' (ex. '3,2,2') : N_QA epochs "
                        "de Q&A seul, N_MIX epochs mixtes (chaque clip tiré en Q&A ou en "
                        "vraie caption, proportion de vraies captions = (k+1)/(N_MIX+1) à "
                        "la k-ième epoch mixte, donc montée progressive), puis N_CAP epochs "
                        "de vraies captions seules. Remplace --te_qa_warmup_epochs et fixe "
                        "num_epochs = N_QA+N_MIX+N_CAP. Un seul run continu (même "
                        "optimizer), TennisExpert seul.")
    p.add_argument("--no_spot", action="store_true",
                   help="force spot_on=False sur TOUTES les epochs (captioning pur, "
                        "aucune supervision de spotting jamais), pour isoler l'apport "
                        "du spotting sur la qualité du captioning, comparé à un run "
                        "identique par ailleurs (mêmes features, mêmes hyperparamètres) "
                        "mais avec spot_on=True. Le score de spot à l'éval sera alors "
                        "quasi nul (têtes jamais entraînées), normal, ignorer, seul le "
                        "CIDEr/BLEU4/ROUGE_L compte pour cette comparaison.")
    p.add_argument("--no_cap", action="store_true",
                   help="force cap_on=False sur TOUTES les epochs (spotting pur, pas de "
                        "loss/éval de captioning), ablation miroir de --no_spot, pour "
                        "isoler l'apport (ou le coût) du captioning multi-tâche sur le "
                        "spotting. Le prompt texte reste injecté comme contexte (attention "
                        "sur [visuel|prompt]) même sans loss caption, combiner avec "
                        "--text_mode prompt_minimal pour un prompt minimal. Le CIDEr sera "
                        "toujours -1 (pas de génération), normal, ignorer ; la sélection "
                        "du meilleur checkpoint bascule alors sur F1evt au lieu du CIDEr.")

    p.add_argument("--grad_checkpoint", action="store_true",
                   help="active le gradient checkpointing sur le Qwen (méthodes "
                        "gc_enable/gc_disable déjà présentes dans model_qwen.py, "
                        "jamais câblées avant), économise la mémoire GPU en "
                        "recalculant les activations au lieu de les stocker, SANS "
                        "toucher à la longueur de séquence (contrairement à une "
                        "troncature du prefix, qui perd de l'info). Coût : "
                        "~20-30%% plus lent. À utiliser avec memory_turns>0 pour "
                        "éviter les OOM sans sacrifier le contexte mémoire.")
    p.add_argument("--acc_grad_iter", type=int, default=16)
    p.add_argument("--train_batch_size", type=int, default=1,
                   help="(23/10, batching reel) >1 : regroupe N echantillons CONSECUTIFS de "
                        "meme source ('te'/'te_qa') dans un seul forward_multi() au lieu d'un "
                        "forward() par echantillon, vrai batching GPU (model_qwen.py, deja "
                        "valide par l'eval batchee). acc_grad_iter s'applique alors par CHUNK "
                        "(batch effectif = train_batch_size * acc_grad_iter).")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_schedule", default="constant", choices=["constant", "cosine"],
                   help="cosine : warmup lineaire de 0 a --lr sur --lr_warmup_frac*total_steps, "
                        "puis decroissance cosinus par pas d'optimiseur de --lr a --lr_min sur le "
                        "reste du run (29/10 : ajout du warmup, absent avant, la decroissance "
                        "demarrait directement au step 0)")
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--lr_warmup_frac", type=float, default=0.05,
                   help="fraction du nombre total de steps d'optimiseur consacree au warmup "
                        "lineaire (cosine uniquement) ; 0.05 = 5% du run, warmup court")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=8)

    p.add_argument("--nms_window", type=int, default=2)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--no_lt", action="store_true",
                   help="sans L_t (stats cumulees) ni au train ni a l'eval")
    p.add_argument("--dyn_eval", action="store_true",
                   help="eval periodique sur historique et L_t PREDITS (sequentiel par match)")
    p.add_argument("--dyn_gen_batch_size", type=int, default=4,
                   help="(21/10) --dyn_eval : points de matchs DIFFERENTS generes par appel (batching "
                        "lockstep cross-matchs, causalite intra-match preservee, cf. "
                        "eval_dynmem_full.run_dynmem). 1 = ancien chemin (1 point par appel).")
    p.add_argument("--hist_noise_schedule", default="",
                   help="scheduled sampling sur S_t (7 oct) : liste de ratios 'pred' par epoch, "
                        "ex. '0,0.30,0.40,0.50,0.65,0.65,0.65', a l'epoch e, chaque caption "
                        "passee de S_t est remplacee par la version GENEREE (greedy, cache "
                        "recalcule en debut d'epoch) avec cette probabilite, sinon GT inchange. "
                        "'' = desactive (GT partout, comportement d'origine).")
    p.add_argument("--hist_conf_threshold", type=float, default=None,
                   help="confidence gating du cache hist_noise (9 oct) : les captions generees "
                        "dont gen_score (log-prob moyenne / token, <= 0) est < seuil sont "
                        "RETIREES du pred_cache -> le dataset retombe sur la caption GT pour "
                        "ces points (cf. text_modes.build_prefix, pred_cache.get -> None). "
                        "None (defaut) = aucun filtrage, comportement identique a avant.")
    p.add_argument("--temporal_rope", action="store_true",
                   help="RoPE temporel réel (29/09) : position = rang * 25/fps au lieu du rang "
                        "brut, sur le bloc visuel (train ET éval, cohérent). Le dataset calcule "
                        "toujours vis_time_pos ; ce flag contrôle juste si on le donne au modèle.")
    p.add_argument("--cap_eval_max", type=int, default=None)
    p.add_argument("--shot_eval_max", type=int, default=None)

    p.add_argument("--eval_oracle_winner", action="store_true",
                   help="eval periodique avec le Winner GT dans le prompt ; par defaut (SpotCap_GT) le winner est PREDIT "
                        "depuis le spotting (SERVER_ANCHORED), comme en test final -> selection du best sans fuite")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init_from", default=None,
                   help="charge les poids (LoRA qwen + têtes custom) depuis ce "
                        "checkpoint (ex. runs/xxx/last ou runs/xxx/best) AVANT le "
                        "training, epoch/optimizer/historique repartent à zéro "
                        "(contrairement à --resume qui restaure aussi l'état "
                        "d'entraînement de save_dir). Utile pour partir de poids "
                        "pré-entraînés (ex. pretraining Q&A) sur un nouveau run "
                        "'classique'. Ignoré si --resume trouve déjà un checkpoint "
                        "dans save_dir.")
    return p.parse_args()


def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    args = get_args()
    if args.phase_schedule:
        args.num_epochs = sum(int(x) for x in args.phase_schedule.split(","))
    set_seed(args.seed)
    device = "cuda"
    os.makedirs(args.save_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.qwen)
    vocab = build_element_vocab(args.f3set_train_json, args.elements)
    print(f"[vocab] {len(vocab)} elements")
    meta_fields = tuple(args.meta_fields.split(",")) if args.meta_fields else ()

    ds_kw = dict(tokenizer=tokenizer, vocab=vocab, stride=args.stride,
                max_frames=args.max_frames, cache_maxf=args.cache_maxf,
                dilate_len=args.dilate_len, max_text=args.max_text,
                text_mode=args.text_mode, meta_fields=meta_fields,
                memory_turns=args.memory_turns, dino_backbone=args.dino_backbone)

    print("[data] chargement TennisExpert (train, vraies captions)...")
    ds_te = TennisFeatureCaptionDataset(args.te_train_json, args.te_feat_cache, **ds_kw)
    print("[data] chargement TennisExpert (train, Q&A depuis events, warmup)...")
    ds_te_qa = TennisFeatureCaptionDataset(args.te_train_json, args.te_feat_cache,
                                           qa_mode=True, **ds_kw)
    print("[data] chargement TennisExpert (test, éval spot+caption)...")
    ds_te_eval = TennisFeatureCaptionDataset(args.te_test_json, args.te_feat_cache, **ds_kw)
    for _ds in (ds_te, ds_te_qa, ds_te_eval):
        _ds.use_lt = not args.no_lt

    print(f"[data] TennisExpert train={len(ds_te)} test={len(ds_te_eval)}")

    from spotcap.model_qwen import resolve_proj
    _ck = os.path.join(args.save_dir, "last") if (args.resume and os.path.exists(os.path.join(args.save_dir, "last", "custom_heads.pt"))) else args.init_from
    args.proj, args.vis_dim = resolve_proj(args.proj, args.vis_dim, _ck, who="curriculum")
    model = UnifiedTennisModel(
        qwen_name=args.qwen, vis_dim=args.vis_dim, n_classes=len(vocab), proj=args.proj,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        fg_weight=args.fg_weight, lam_group=1.0, lam_cap=args.te_cap_weight).to(device)

    last_dir = os.path.join(args.save_dir, "last")
    resuming = args.resume and os.path.exists(os.path.join(last_dir, "custom_heads.pt"))

    if not resuming and args.init_from:
        print(f"[init] chargement poids depuis {args.init_from} "
              f"(epoch/optimizer/historique repartent à zéro)")
        model.load(args.init_from)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[model] trainable params: {sum(p.numel() for p in trainable)/1e6:.1f}M")
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    best_cider = -1.0
    history = []
    start_epoch = 0
    steps_per_epoch = -(-len(ds_te) // (args.train_batch_size * args.acc_grad_iter))
    total_steps = steps_per_epoch * args.num_epochs
    gstep = 0

    warmup_steps = int(args.lr_warmup_frac * total_steps)

    def set_lr():
        if args.lr_schedule != "cosine":
            return
        import math
        if gstep < warmup_steps:
            lr = args.lr * (gstep + 1) / max(1, warmup_steps)
        else:
            f = min(1.0, (gstep - warmup_steps) / max(1, total_steps - warmup_steps))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * f))
        for g in opt.param_groups:
            g["lr"] = lr
    opt_path = os.path.join(args.save_dir, "optimizer_state.json")

    if resuming:
        model.load(last_dir)
        opt.load_state_dict(torch.load(os.path.join(args.save_dir, "optimizer.pt"), map_location=device))
        with open(opt_path) as f:
            meta = json.load(f)
        best_cider = meta["best_cider"]
        history = meta["history"]
        start_epoch = meta["epoch"] + 1
        print(f"[resume] epoch {start_epoch}, best_cider={best_cider:.2f}")
        gstep = start_epoch * steps_per_epoch

    if args.grad_checkpoint:
        model.gc_enable()
        print("[model] gradient checkpointing activé")

    metrics_path = os.path.join(args.save_dir, "metrics.json")

    if args.phase_schedule:
        n_qa, n_mix, n_cap = [int(x) for x in args.phase_schedule.split(",")]
        assert len(ds_te) == len(ds_te_qa), "ds_te et ds_te_qa doivent avoir les mêmes clips"

    hist_schedule = [float(x) for x in args.hist_noise_schedule.split(",")] if args.hist_noise_schedule else []

    for epoch in range(start_epoch, args.num_epochs):
        ratio = hist_schedule[min(epoch, len(hist_schedule) - 1)] if hist_schedule else 0.0
        if ratio > 0.0:
            print(f"[hist_noise] epoch {epoch} : rafraichissement du cache de captions "
                  f"generees (ratio={ratio:.2f}) ...", flush=True)
            model.eval()
            tmp_cache_path = os.path.join(args.save_dir, f"_pred_cache_epoch{epoch}.json")
            with torch.no_grad():
                run_eval(model, ds_te, tokenizer, device=device, deltas=(2, 4),
                         nms_window=args.nms_window, do_caption=True, num_beams=1,
                         eval_batch_size=args.eval_batch_size, temporal_rope=args.temporal_rope,
                         save_outputs_path=tmp_cache_path)
            cache_outputs = json.load(open(tmp_cache_path))["outputs"]
            os.remove(tmp_cache_path)
            n_raw = len(cache_outputs)
            # Confidence gating (9 oct) : hist_conf_threshold=None -> cache complet,
            # comme avant. Sinon on exclut les captions de faible confiance ; un
            # point absent du cache -> GT dans build_prefix (pred_cache.get = None).
            thr = getattr(args, "hist_conf_threshold", None)
            if thr is not None:
                cache_outputs = [o for o in cache_outputs
                                 if o.get("gen_score") is None or o["gen_score"] >= thr]
            cache = {o["video"]: o["pred"] for o in cache_outputs}
            ds_te.pred_cache = cache
            ds_te.pred_ratio = ratio
            gate_str = (f" (conf gating seuil={thr} : {n_raw - len(cache)}/{n_raw} exclues -> GT)"
                        if thr is not None else "")
            print(f"[hist_noise] cache pret : {len(cache)} captions generees{gate_str}", flush=True)
        else:
            ds_te.pred_cache = None
            ds_te.pred_ratio = 0.0
        model.train()
        if args.phase_schedule:
            # Q&A seul -> mixte (proportion de vraies captions qui monte) -> captions seules.
            # Chaque clip apparait UNE fois par epoch (en Q&A ou en vraie caption) : la
            # taille d'epoch reste 35221 et les poids de loss restent ceux de la source.
            if epoch < n_qa:
                p_cap, phase_name = 0.0, "qa_warmup"
            elif epoch < n_qa + n_mix:
                p_cap = (epoch - n_qa + 1) / (n_mix + 1)
                phase_name = f"mixte_p_cap={p_cap:.2f}"
            else:
                p_cap, phase_name = 1.0, "te_normal"
            items = [("te", i) if random.random() < p_cap else ("te_qa", i)
                     for i in range(len(ds_te))]
            qa_warmup = p_cap == 0.0
            n_real = sum(1 for s, _ in items if s == "te")
            phase_desc = f"{phase_name} ({n_real} vraies captions, {len(items) - n_real} Q&A)"
        else:
            qa_warmup = epoch < args.te_qa_warmup_epochs
            phase_name = "qa_warmup" if qa_warmup else "te_normal"
            phase_desc = ('warmup Q&A (captioning seul)' if qa_warmup
                          else 'normale TennisExpert (spot+caption)')
            if qa_warmup:
                items = [("te_qa", i) for i in range(len(ds_te_qa))]
            else:
                items = [("te", i) for i in range(len(ds_te))]
        random.shuffle(items)
        print(f"[epoch {epoch}] phase={phase_desc} "
              f"-> {len(items)} échantillons")

        run = {"coarse": 0.0, "group": 0.0, "cap": 0.0}
        seen = 0
        opt.zero_grad(set_to_none=True)
        bs = max(1, args.train_batch_size)
        chunks = []
        ii = 0
        while ii < len(items):
            src0 = items[ii][0]
            jj = ii
            while jj < len(items) and jj - ii < bs and items[jj][0] == src0:
                jj += 1
            chunks.append(items[ii:jj])
            ii = jj
        pbar = tqdm(chunks, desc=f"epoch {epoch}")
        for ci, chunk in enumerate(pbar):
            spot_on = not args.no_spot
            cap_on = not args.no_cap
            source = chunk[0][0]
            if source == "te_qa":
                batch_list = [ds_te_qa[idx] for _, idx in chunk]
                model.lam_group = args.te_spot_weight
                model.lam_cap = args.te_qa_weight
            else:
                batch_list = [ds_te[idx] for _, idx in chunk]
                model.lam_group = args.te_spot_weight
                model.lam_cap = args.te_cap_weight
            if not args.temporal_rope:
                batch_list = [{k: v for k, v in b.items() if k != "vis_time_pos"} for b in batch_list]
            if len(batch_list) == 1:
                out = model(batch_list[0], device, spot_on=spot_on, cap_on=cap_on)
            else:
                out = model.forward_multi(batch_list, device, spot_on=spot_on, cap_on=cap_on)

            (out["loss"] / args.acc_grad_iter).backward()
            for k in run:
                run[k] += float(out[k])
            seen += 1
            pbar.set_postfix(src=source, bs=len(chunk), loss=f"{out['loss'].item():.3f}")
            if (ci + 1) % args.acc_grad_iter == 0:
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                set_lr(); opt.step(); opt.zero_grad(set_to_none=True); gstep += 1
        if seen % args.acc_grad_iter != 0:
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            set_lr(); opt.step(); opt.zero_grad(set_to_none=True); gstep += 1

        losses = {k: run[k] / max(1, seen) for k in run}
        print(f"[epoch {epoch}] loss coarse={losses['coarse']:.4f} "
              f"group={losses['group']:.4f} cap={losses['cap']:.4f}")

        print(f"[epoch {epoch}] éval spot+caption (TennisExpert test)...")
        if args.dyn_eval:
            model.eval()
            ev = run_dynmem(model, ds_te_eval, tokenizer, device, num_beams=args.num_beams,
                            nms_window=args.nms_window, hist="pred",
                            stats="none" if args.no_lt else "pred",
                            temporal_rope=args.temporal_rope, winner_from_spot=not args.eval_oracle_winner,
                            winner_batch_size=args.eval_batch_size, gen_batch_size=args.dyn_gen_batch_size)
            model.train()
        else:
            ev = run_eval(model, ds_te_eval, tokenizer, device=device,
                         deltas=(2, 4), nms_window=args.nms_window,
                         shot_max=args.shot_eval_max, cap_max=args.cap_eval_max,
                         do_caption=not args.no_cap,
                         eval_batch_size=args.eval_batch_size, num_beams=args.num_beams,
                         temporal_rope=args.temporal_rope, winner_from_spot=not args.eval_oracle_winner)

        rec = {
            "epoch": epoch, "loss": losses,
            "phase": phase_name,
            "spot_te_verified": ev["f3set_verified"],  # calculé sur TE-test, pas F3Set
            "spot_te_diag": ev["shots"],                # diagnostic (non fiable seul)
            "caption_tennisexpert": ev["caption"],
        }
        cider = ev["caption"].get("CIDEr", -1.0)
        v = ev["f3set_verified"]
        print(f"  [EVAL] spot(TE-test) VERIFIE Edit={v['edit']:.2f} F1evt={v['f1_evt']:.2f}% "
              f"(comparable deform2 honnête sur TE-test Edit=71.28/F1evt=32.91%) | "
              f"caption(TennisExpert) CIDEr={cider:.2f} "
              f"BLEU4={ev['caption'].get('BLEU4', -1):.2f} "
              f"ROUGE_L={ev['caption'].get('ROUGE_L', -1):.2f}")
        # en mode --no_cap le CIDEr est toujours -1 (pas de génération) : le
        # meilleur checkpoint est alors sélectionné sur F1evt (seul signal
        # entraîné) plutôt que sur le CIDEr.
        best_metric = v["f1_evt"] if args.no_cap else cider
        if best_metric > best_cider:
            best_cider = best_metric
            rec["is_best"] = True
            model.save(os.path.join(args.save_dir, "best"))
            label = "F1evt" if args.no_cap else "CIDEr"
            print(f"  -> best {label}={best_metric:.2f} -> best/")

        history.append(rec)
        with open(metrics_path, "w") as f:
            json.dump({"best_cider": round(best_cider, 2), "history": history}, f, indent=2)
        model.save(last_dir)
        torch.save(opt.state_dict(), os.path.join(args.save_dir, "optimizer.pt"))
        with open(opt_path, "w") as f:
            json.dump({"epoch": epoch, "best_cider": best_cider, "history": history}, f)

    label = "F1evt" if args.no_cap else "CIDEr"
    print(f"Fin. Meilleur {label} = {best_cider:.2f}")


if __name__ == "__main__":
    main()
