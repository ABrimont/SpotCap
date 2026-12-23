import argparse, json, os
import torch
from transformers import AutoTokenizer
from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset, build_element_vocab
from spotcap.model_qwen import UnifiedTennisModel
from spotcap.text_modes import build_prefix_dynmem, build_long_term_stats_text_from_counts, clean_caption
from spotcap.eval_tennis import (decode_pred_events, _verified_pred_seq, _verified_gt_seq, caption_metrics,
                                  audio_list_from_items)
from spotcap.group_heads import update_stats_from_events, lt_meta_begin, lt_meta_end
from spotcap.f3set_metrics import compute_edit_and_f1evt


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qwen", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--vis_dim", type=int, default=2048)
    p.add_argument("--dino_backbone", default="dinov2_vits14")
    p.add_argument("--f3set_train_json", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "GT_TE_train_corrected.json"))
    p.add_argument("--elements", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "elements.json"))
    p.add_argument("--test_json", default="data/test_clean.json")
    p.add_argument("--te_feat_cache", default="feat_cache_tennisexpert_pretrained_e2e")
    p.add_argument("--memory_turns", type=int, default=4)
    p.add_argument("--max_frames", type=int, default=2048)
    p.add_argument("--cache_maxf", type=int, default=2048)
    p.add_argument("--lora_r", type=int, default=256)
    p.add_argument("--lora_alpha", type=int, default=512)
    p.add_argument("--num_beams", type=int, default=5)
    p.add_argument("--nms_window", type=int, default=2)
    p.add_argument("--n_matches", type=int, default=0, help="0 = tous les matchs du test")
    p.add_argument("--length_alpha", type=float, default=1.0)
    p.add_argument("--rep_penalty", type=float, default=1.0)
    p.add_argument("--hist", default="pred", choices=["pred", "gt"],
                   help="captions passees : generees (pred) ou GT (gt)")
    p.add_argument("--stats", default="pred", choices=["pred", "none", "gt", "meta"],
                   help="L_t : predit, absent, GT, ou deterministe depuis point_outcome (meta)")
    p.add_argument("--temporal_rope", action="store_true",
                   help="passe vis_time_pos au modele (requis pour les ckpts entraines avec --temporal_rope)")
    p.add_argument("--conf_threshold", type=float, default=None,
                   help="confidence gating (9 oct, inference seule) : seuil sur gen_score "
                        "(log-prob moyenne / token de la caption generee, <= 0). Un point dont "
                        "gen_score < seuil n'est PAS reinjecte : ni dans S_t (memory_caps) ni "
                        "dans L_t (update_stats_from_events saute). None (defaut) = aucun "
                        "filtrage, comportement strictement identique a avant. Ex. -0.6")
    p.add_argument("--gen_batch_size", type=int, default=4,
                   help="(21/10) points de matchs DIFFERENTS generes par appel (lockstep cross-matchs, "
                        "causalite intra-match preservee, cf. run_dynmem). 1 = ancien chemin sequentiel.")
    p.add_argument("--winner_batch_size", type=int, default=None,
                   help="(03/11) batch de la passe A (spotting -> winner predit, sur TOUT le test, tri par longueur). "
                        "None (defaut) = min(2, gen_batch_size), comportement d'avant.")
    p.add_argument("--invariant", action="store_true",
                   help="(03/11) protocole CANONIQUE invariant a la composition des batchs : force "
                        "gen_batch_size=1 et winner_batch_size=1 (aucun padding, formes GEMM = f(clip seul)), "
                        "TF32 et reductions bf16/fp16 reduites coupes. Sortie bit-identique quel que soit le sous-ensemble/l'ordre des matchs "
                        "(et donc shardable par match / GPU). Sans --invariant : chiffres dependants de la "
                        "composition des batchs bf16 (+-1.5 CIDEr mesure sur 939 clips bs2 vs bs4).")
    p.add_argument("--oracle_winner", action="store_true",
                   help="garde le Winner GT dans le prompt (reference oracle). Par defaut (comme "
                        "train_curriculum_te_qa.py --dyn_eval) le winner est PREDIT depuis le spotting "
                        "(passe 1, SERVER_ANCHORED, cf. eval_tennis.predict_winners_from_spot).")
    p.add_argument("--live_out", default=None,
                   help="(03/11) chemin d'un fichier de checkpoint intermediaire, reecrit (atomique) "
                        "toutes les --live_every captions avec les outputs/metriques du sous-ensemble "
                        "deja genere (estimation, pas le score final). None (defaut) = aucun checkpoint, "
                        "comportement inchange. N'ajoute aucun json.dump bloquant sur la boucle principale.")
    p.add_argument("--live_every", type=int, default=200,
                   help="(03/11) frequence (en nb de captions) du checkpoint --live_out.")
    return p.parse_args()


def _ngram_f1(a, b, n_max=4):
    """Utilite MBR (25/10) : moyenne sur n=1..4 du F1 des n-grammes (multi-ensembles) entre deux
    listes de tokens (proxy symetrique et sans idf de BLEU/CIDEr, calcule en pur python)."""
    import collections
    if not a or not b:
        return 0.0
    f = []
    for n in range(1, n_max + 1):
        ca = collections.Counter(tuple(a[i:i + n]) for i in range(len(a) - n + 1))
        cb = collections.Counter(tuple(b[i:i + n]) for i in range(len(b) - n + 1))
        if not ca or not cb:
            break
        ov = sum((ca & cb).values())
        p, r = ov / max(1, sum(ca.values())), ov / max(1, sum(cb.values()))
        f.append(0.0 if ov == 0 else 2 * p * r / (p + r))
    return sum(f) / len(f) if f else 0.0


def mbr_pick(cand_texts, cand_scores=None, temperature=None):
    """Minimum-Bayes-risk sur les faisceaux (25/10, zero poids) : renvoie l'indice du candidat
    qui maximise l'utilite moyenne (_ngram_f1) contre les AUTRES candidats, ponderee par
    softmax(score/temperature) si temperature est donnee (None = poids uniformes). Un seul
    candidat -> 0. Les textes sont tokenises par .lower().split()."""
    import math
    toks = [t.lower().split() for t in cand_texts]
    K = len(toks)
    if K <= 1:
        return 0
    if temperature and cand_scores is not None:
        m = max(cand_scores)
        w = [math.exp((s - m) / temperature) for s in cand_scores]
    else:
        w = [1.0] * K
    best, best_u = 0, -1.0
    for i in range(K):
        num = sum(w[j] * _ngram_f1(toks[i], toks[j]) for j in range(K) if j != i)
        den = sum(w[j] for j in range(K) if j != i)
        u = num / den if den > 0 else 0.0
        if u > best_u:
            best, best_u = i, u
    return best


def _write_live_checkpoint(live_out, results, total):
    """(03/11) Checkpoint intermediaire non-bloquant : snapshot des points deja termines
    (quel que soit leur ordre d'arrivee, matchs lockstep => pas forcement contigus),
    metriques edit/F1evt/caption calculees sur ce SOUS-ENSEMBLE (estimation, pas le score
    final). Ecriture atomique (tmp + os.replace) pour qu'une lecture concurrente ne voie
    jamais un fichier a moitie ecrit. N'affecte aucun run existant (live_out=None par defaut)."""
    items = list(results.values())
    if not items:
        return
    verified = compute_edit_and_f1evt([r["vp"] for r in items], [r["vg"] for r in items], delta=1)
    caps = caption_metrics([r["hyp"] for r in items], [r["ref"] for r in items])
    snap = {"n_done": len(items), "n_total": total, "final": False,
            "metrics": {"edit": verified["edit"], "f1_evt": verified["f1_evt"] * 100,
                        **{k: float(v) for k, v in caps.items()}},
            "outputs": [r["out"] for r in items]}
    tmp = live_out + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(snap, f, ensure_ascii=False)
        os.replace(tmp, live_out)
    except Exception as ex:
        print(f"[dynmem] live checkpoint ecriture echouee : {ex}", flush=True)


def run_dynmem(model, ds, tok, device, num_beams=1, nms_window=2,
               hist="pred", stats="pred", n_matches=0, length_alpha=1.0, rep_penalty=1.0,
               temporal_rope=False, conf_threshold=None, winner_from_spot=False, winner_batch_size=8,
               gen_batch_size=4, winner_clf=None, audio=None, winner_vote=False, postproc=None,
               mbr=None, save_cands=False, length_alpha_fault=None, live_out=None, live_every=200, pad_to=None):
    """mbr (25/10, inference seule) : None -> le meilleur faisceau (inchange). "uniform" -> reranking
    MBR des num_beams faisceaux finis (mbr_pick, poids uniformes) ; "soft" -> poids softmax des scores
    normalises (temperature 0.1). La legende retenue est celle reinjectee dans S_t. Exige num_beams>1
    pour avoir un effet. save_cands : ecrit outputs[i]["cands"] = [(texte, score)] de tous les
    faisceaux (oracle / reranking hors-ligne), sans changer la selection si mbr=None.
    length_alpha_fault (25/10) : alpha de longueur SPECIFIQUE aux clips dont le vainqueur predit par
    la passe A est None (= faute de 1er service isolee, reference courte, cf. meta_prompt['winner']
    PREDIT deja ecrit par predict_winners_from_spot) ; None -> length_alpha partout (inchange).
    Ne lit aucune GT : meta_prompt['winner'] est la prediction de la passe A."""
    """audio (23/10, adaptateur audio) : None -> inchange. Sinon un classifieur audio de faute externe
    (objet .embed(), non inclus dans cette release) : exige winner_from_spot=True
    (les tokens audio sont calcules sur les services PREDITS par la passe A, cf. predict_winners_from_spot)
    et la generation (passe B) recoit ces memes tokens (audio_list) via item["audio_feat"]."""
    """gen_batch_size (21/10, batching "lockstep" CROSS-matchs) : la generation reste strictement
    SEQUENTIELLE a l'interieur d'un match (le prompt du point t contient les legendes GENEREES
    des points t-4..t-1 de CE match + L_t cumule depuis ses events predits), mais les matchs
    sont independants : a chaque iteration on genere le point COURANT de chaque match encore
    actif, par chunks de gen_batch_size points (de matchs differents, tries par longueur pour
    limiter le padding), en un seul appel spot_and_caption_batch par chunk. L'etat de chaque
    match (memory_caps, player_stats, pending, pointeur) n'est avance qu'une fois SON resultat
    ecrit ; un match termine sort de la liste active (le batch retrecit, aucune ligne morte).
    Les resultats sont indexes par (match, point) et reassembles a la fin dans l'ordre d'origine
    (match_groups() puis chronologique) -> outputs/hyps/refs/verified_* identiques a la version
    sequentielle. gen_batch_size=1 = exactement l'ancien chemin (1 point par appel).
    Nb d'appels generate : sum_m len(match_m) avant -> sum_j ceil(n_actifs(j)/B) apres."""
    if winner_from_spot:
        from spotcap.eval_tennis import predict_winners_from_spot, restore_gt_winners
        info = predict_winners_from_spot(model, ds, device, nms_window=nms_window, temporal_rope=temporal_rope,
                                         batch_size=winner_batch_size, winner_clf=winner_clf,
                                         audio=audio, winner_vote=winner_vote, postproc=postproc)   # 23/10 : tete winner R2b optionnelle ; audio = passe A2 ; 25/10 : vote par jeu de service ; 06/11 : postproc (merge/phantom/winner_mostconf/side_pair)
        print(f"[winner_from_spot] {info}", flush=True)
        try:
            out = run_dynmem(model, ds, tok, device, num_beams=num_beams, nms_window=nms_window, winner_from_spot=False,
                             hist=hist, stats=stats, n_matches=n_matches, length_alpha=length_alpha, rep_penalty=rep_penalty,
                             temporal_rope=temporal_rope, conf_threshold=conf_threshold, gen_batch_size=gen_batch_size,
                             audio=audio, mbr=mbr, save_cands=save_cands, length_alpha_fault=length_alpha_fault,
                             live_out=live_out, live_every=live_every, pad_to=pad_to)
        finally:
            restore_gt_winners(ds)
        out["winner_from_spot"] = info
        return out

    """conf_threshold (9 oct, confidence gating) : None -> comportement d'origine
    (CHAQUE point generee est reinjecte dans memory_caps et player_stats, quelle que
    soit sa confiance). Si un float est donne, les points dont out["gen_score"]
    (cf. model_qwen.spot_and_caption_batch) est < conf_threshold sont evalues
    normalement (ils comptent dans les metriques) mais ne sont PAS reinjectes :
      (a) leur caption n'entre pas dans memory_caps (le tour est saute pour S_t,
          les 4 tours suivants voient donc le dernier point CONFIANT a la place) ;
      (b) update_stats_from_events n'est pas appele -> L_t n'est pas pollue.
    Le score de chaque point est ecrit dans outputs[i]["gen_score"] (et "gated"
    True/False) pour pouvoir calibrer le seuil a posteriori."""
    groups = ds.match_groups()
    matches = list(groups.values())
    if n_matches:
        matches = matches[:n_matches]
    C = ds.C
    total = sum(len(g) for g in matches)
    B = max(1, int(gen_batch_size))
    M = len(matches)
    # ---- etat PAR MATCH (strictement separe : un match ne voit jamais l'etat d'un autre) ---- #
    memory_caps = [[] for _ in range(M)]
    player_stats = [{} for _ in range(M)]
    pending = [None] * M
    ptr = [0] * M                       # index du prochain point a generer dans matches[m]
    results = {}                        # (m, j) -> resultat du j-eme point du match m
    done = 0
    n_gated = 0
    n_calls = 0
    next_print = 200
    next_live = live_every

    def _begin_point(m):
        """Construit l'entree du point COURANT du match m (prefix depuis l'etat de CE match).
        Identique au debut de l'ancienne boucle sequentielle (y compris lt_meta_begin, appele
        exactement une fois par point, AVANT le prefix)."""
        k = matches[m][ptr[m]]
        clip = ds.clips[k]
        item = ds._get(k)
        if stats == "pred":
            stats_text = build_long_term_stats_text_from_counts(player_stats[m])
        elif stats == "gt":
            stats_text = ds._gt_longterm_stats_text(k)
        elif stats == "meta":
            pending[m] = lt_meta_begin(player_stats[m], pending[m], clip)
            stats_text = build_long_term_stats_text_from_counts(player_stats[m])
        else:
            stats_text = ""
        if hist == "gt":
            caps_in = [{"caption": h.get("caption", ""), "meta_prompt": h.get("meta_prompt", {})}
                       for h in ds.mem_index.get(k, [])[-ds.memory_turns:]]
        else:
            caps_in = memory_caps[m]
        prefix_text = build_prefix_dynmem(clip, ds.text_mode, ds.meta_fields,
                                          caps_in, ds.memory_turns,
                                          predicted_stats_text=stats_text)
        pre_ids, post_ids = ds._encode_prefix_split(prefix_text)
        prefix_ids = torch.tensor(post_ids, dtype=torch.long)
        pre_t = torch.tensor(pre_ids, dtype=torch.long) if pre_ids else None
        seq_len = item["feature"].shape[0] + prefix_ids.numel() + (pre_t.numel() if pre_t is not None else 0)
        return {"m": m, "k": k, "clip": clip, "item": item, "prefix_ids": prefix_ids, "pre_t": pre_t,
                "stats_text": stats_text, "seq_len": seq_len}

    def _end_point(e, out):
        """Post-traitement du point e avec la sortie `out` du modele : met a jour l'etat de SON
        match (memory_caps/player_stats/pending) et range le resultat sous (m, j). Identique a la
        fin de l'ancienne boucle sequentielle."""
        nonlocal n_gated
        m, clip, item = e["m"], e["clip"], e["item"]
        coarse_prob = torch.softmax(out["coarse_logits"], dim=-1).cpu().numpy()
        gl = {kk: v.cpu() for kk, v in out["group_logits"].items()}
        pred_events = decode_pred_events(coarse_prob, gl, nms_window)
        hyp = tok.decode(out["gen"], skip_special_tokens=True).strip()
        ref = clean_caption(clip.get("caption", "")).strip()
        # gen_score : absent (None) si un ancien modele/chemin ne le fournit pas
        # -> jamais filtre (equivalent a conf_threshold=None pour ce point).
        gen_score = out.get("gen_score", None)
        cands_txt = None
        if out.get("cands"):
            cands_txt = [(tok.decode(ids, skip_special_tokens=True).strip(), float(s)) for ids, s in out["cands"]]
            if mbr is not None:
                pick = mbr_pick([t for t, _ in cands_txt], [s for _, s in cands_txt],
                                temperature=0.1 if mbr == "soft" else None)
                hyp, gen_score = cands_txt[pick]

        # ---- confidence gating (9 oct) ------------------------------------ #
        # Par defaut (conf_threshold=None) : gated=False pour tout point ->
        # reinjection systematique, strictement le comportement d'origine.
        gated = (conf_threshold is not None and gen_score is not None
                 and gen_score < conf_threshold)
        if not gated:
            memory_caps[m].append({"caption": hyp, "meta_prompt": clip.get("meta_prompt", {})})
            if stats != "meta":
                # serve_num (29/10) : deja PREDIT dans meta_prompt par la passe 1
                # (predict_winners_from_spot, winner_from_spot=True, appelee avant
                # cette boucle), debloque double_faults/1stSrv%/split retour cote
                # predit, cf. update_stats_from_events. None si winner_from_spot
                # desactive -> comportement legacy inchange (champs a 0).
                update_stats_from_events(player_stats[m], [attrs for _, attrs in pred_events],
                                         clip.get("near_name"), clip.get("far_name"),
                                         serve_num=(clip.get("meta_prompt") or {}).get("serve_num"))
        else:
            n_gated += 1
        if stats == "meta":
            # deterministe (GT point_outcome) : toujours mis a jour, meme si gated,
            # car independant de la confiance du modele (ce n'est pas du texte genere).
            pending[m] = lt_meta_end(player_stats[m], pending[m], clip, n_events=len(pred_events))

        results[(m, ptr[m])] = {
            "vp": _verified_pred_seq(coarse_prob, gl, nms_window, C),
            "vg": _verified_gt_seq(clip, item["kept_idxs"].tolist(), ds.elem2idx, C),
            "hyp": hyp, "ref": ref,
            "out": {"video": clip["video"], "ref": ref, "pred": hyp,
                    "gen_score": gen_score, "gated": bool(gated),
                    "stats_text": e["stats_text"],
                    "pred_events": [{"frame": int(p), "attrs": sorted(attrs)}
                                    for p, attrs in pred_events],
                    **({"cands": cands_txt} if (save_cands and cands_txt is not None) else {})}}
        ptr[m] += 1

    def _alpha_for(chunk):
        """length_alpha par sample : length_alpha_fault pour les clips dont le vainqueur PREDIT est None."""
        if length_alpha_fault is None:
            return length_alpha
        return [length_alpha_fault if (e["clip"].get("meta_prompt") or {}).get("winner") is None else length_alpha
                for e in chunk]

    # ---- boucle lockstep : iteration j = le j-eme point de chaque match encore actif ------- #
    active = [m for m in range(M) if ptr[m] < len(matches[m])]
    while active:
        cur = [_begin_point(m) for m in active]          # un point par match actif, jamais deux du meme match
        cur.sort(key=lambda e: e["seq_len"], reverse=True)   # chunks homogenes en longueur -> padding minimal
        for s in range(0, len(cur), B):
            chunk = cur[s:s + B]
            with torch.no_grad():
                outs = model.spot_and_caption_batch(
                    [e["item"]["feature"] for e in chunk], [e["prefix_ids"] for e in chunk], device,
                    max_new=96, num_beams=num_beams, length_alpha=_alpha_for(chunk), rep_penalty=rep_penalty,
                    pre_ids_list=[e["pre_t"] for e in chunk],
                    vis_time_pos_list=[e["item"]["vis_time_pos"] for e in chunk] if temporal_rope else None,
                    audio_list=audio_list_from_items([e["item"] for e in chunk]) if audio is not None else None,
                    return_cands=(mbr is not None or save_cands), pad_to=pad_to)
            n_calls += 1
            assert len(outs) == len(chunk), (len(outs), len(chunk))
            for e, out in zip(chunk, outs):           # attribution par position = ordre des entrees (contrat de spot_and_caption_batch)
                _end_point(e, out)
                done += 1
            if done >= next_print:
                print(f"[dynmem] {done}/{total} (appels generate={n_calls}, matchs actifs={len(active)})", flush=True)
                if live_out and done >= next_live:
                    _write_live_checkpoint(live_out, results, total)
                    next_live += live_every
                next_print += 200
        active = [m for m in active if ptr[m] < len(matches[m])]   # les matchs termines sortent du batch

    # ---- reassemblage dans l'ordre d'origine (match_groups() puis chronologique) ----------- #
    outputs, verified_preds, verified_gts, hyps, refs = [], [], [], [], []
    for m in range(M):
        for j in range(len(matches[m])):
            r = results[(m, j)]
            verified_preds.append(r["vp"]); verified_gts.append(r["vg"])
            hyps.append(r["hyp"]); refs.append(r["ref"]); outputs.append(r["out"])
    assert len(outputs) == total, (len(outputs), total)
    print(f"[dynmem] {total} points generes en {n_calls} appels generate (gen_batch_size={B})", flush=True)

    if conf_threshold is not None:
        print(f"[dynmem] confidence gating: seuil={conf_threshold} -> {n_gated}/{total} points "
              f"NON reinjectes dans S_t/L_t ({100.0 * n_gated / max(1, total):.1f}%)", flush=True)
    verified = compute_edit_and_f1evt(verified_preds, verified_gts, delta=1)
    caps = caption_metrics(hyps, refs)
    return {"outputs": outputs,
            "f3set_verified": {"edit": verified["edit"], "f1_evt": verified["f1_evt"] * 100},
            "caption": caps,
            "shots": {},
            "conf_gating": {"threshold": conf_threshold, "n_gated": n_gated, "n_total": total}}


def set_invariant_numerics():
    """(03/11) Reglages numeriques du protocole --invariant. L'invariance elle-meme vient de batch=1
    (gen ET winner) : chaque appel ne voit qu'un clip -> formes des GEMM/attention = f(ce clip et son
    historique de match), jamais des voisins de batch. On fige en plus la precision d'accumulation
    (reduction split-K en fp32, pas en bf16/fp16 ; TF32 coupe) : cout mesure nul (generation 2019 s vs
    2017 s / 939 clips), et un changement de defaut torch ne change plus silencieusement les chiffres.
    Mesure 03/11 (939 clips, 5 matchs) : bs1 -> 939/939 captions/pred_events/gen_score bit-identiques
    entre n_matches=5 (passe A sur 4 836 clips) et un sous-ensemble de 6 matchs en ordre inverse."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def protocol_info(args, gen_batch_size, winner_batch_size, model=None):
    """(03/11) Tout ce qui conditionne la numerique de l'eval, ecrit dans le JSON (metrics.protocol)."""
    import platform
    import transformers
    try:
        import peft
        peft_v = peft.__version__
    except Exception:
        peft_v = None
    dtype = None
    if model is not None:
        try:
            dtype = str(next(model.qwen.parameters()).dtype)
        except Exception:
            pass
    m = torch.backends.cuda.matmul
    return {"invariant": bool(args.invariant), "gen_batch_size": int(gen_batch_size),
            "winner_batch_size": int(winner_batch_size), "dtype": dtype,
            "num_beams": args.num_beams, "length_alpha": args.length_alpha, "rep_penalty": args.rep_penalty,
            "nms_window": args.nms_window, "n_matches": args.n_matches, "hist": args.hist, "stats": args.stats,
            "temporal_rope": bool(args.temporal_rope), "oracle_winner": bool(args.oracle_winner),
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "peft": peft_v, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "allow_tf32": m.allow_tf32, "allow_bf16_reduced_precision_reduction": m.allow_bf16_reduced_precision_reduction,
            "allow_fp16_reduced_precision_reduction": m.allow_fp16_reduced_precision_reduction,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "env": {k: os.environ.get(k) for k in ("REORDER_VISUAL", "PROMPT_RALLY", "HIST_WINNER_SERVER")}}


def main():
    args = get_args()
    device = "cuda"
    if args.invariant:
        if args.gen_batch_size != 1 or args.winner_batch_size not in (None, 1):
            print(f"[invariant] gen_batch_size={args.gen_batch_size} / winner_batch_size={args.winner_batch_size} "
                  f"ignores -> 1 / 1", flush=True)
        args.gen_batch_size, args.winner_batch_size = 1, 1
        set_invariant_numerics()
    winner_bs = args.winner_batch_size if args.winner_batch_size is not None else min(2, args.gen_batch_size)
    tok = AutoTokenizer.from_pretrained(args.qwen)
    vocab = build_element_vocab(args.f3set_train_json, args.elements)
    ds = TennisFeatureCaptionDataset(
        args.test_json, args.te_feat_cache, tokenizer=tok, vocab=vocab,
        stride=1, max_frames=args.max_frames, cache_maxf=args.cache_maxf,
        dilate_len=2, max_text=128, text_mode="prompt_meta_memory",
        meta_fields=("names", "score"), memory_turns=args.memory_turns,
        dino_backbone=args.dino_backbone)
    from spotcap.model_qwen import resolve_proj
    proj, args.vis_dim = resolve_proj("auto", args.vis_dim, args.ckpt, who="eval_dynmem")
    model = UnifiedTennisModel(qwen_name=args.qwen, vis_dim=args.vis_dim, n_classes=len(vocab), proj=proj,
                               lora_r=args.lora_r, lora_alpha=args.lora_alpha).to(device)
    model.load(args.ckpt)
    model.eval()
    res = run_dynmem(model, ds, tok, device, num_beams=args.num_beams, nms_window=args.nms_window,
                     hist=args.hist, stats=args.stats, n_matches=args.n_matches,
                     length_alpha=args.length_alpha, rep_penalty=args.rep_penalty,
                     temporal_rope=args.temporal_rope, conf_threshold=args.conf_threshold,
                     gen_batch_size=args.gen_batch_size, winner_from_spot=not args.oracle_winner,
                     winner_batch_size=winner_bs, live_out=args.live_out, live_every=args.live_every)
    protocol = protocol_info(args, args.gen_batch_size, winner_bs, model)
    with open(args.out, "w") as f:
        json.dump({"outputs": res["outputs"],
                   "metrics": {**res["f3set_verified"], **{k: float(v) for k, v in res["caption"].items()},
                               "protocol": protocol},
                   "winner_from_spot": res.get("winner_from_spot"),
                   "conf_gating": res["conf_gating"]},
                  f, ensure_ascii=False)
    print(f"[protocol] {protocol}", flush=True)
    v = res["f3set_verified"]
    cg = res["conf_gating"]
    gate_str = (f" conf_thr={cg['threshold']} gated={cg['n_gated']}/{cg['n_total']}"
                if cg["threshold"] is not None else "")
    print(f"[FINAL] ckpt={args.ckpt} beams={args.num_beams} dynmem(predit) n={len(res['outputs'])}{gate_str} | "
          f"Edit={v['edit']:.2f} F1evt={v['f1_evt']:.2f}% | {res['caption']}", flush=True)


if __name__ == "__main__":
    main()
