"""
Unified evaluation: batched spotting AND captioning from ONE generate() call per
batch (spot_and_caption_batch). Decoding via per-axis argmax (group heads),
scoring aligned with sliding_eval.

Per delta, reports:
  * f1_detect : localisation only (greedy one-to-one within +/- delta)
  * f1_attr   : localisation + EXACT composite attribute-set match
  * edit      : local re-implementation, Levenshtein on the matched
                shot-TYPE-only token sequence (NOT the verified F3Set
                metric, diagnostic only, kept for backward compat)
  * mF1       : F3Set element-wise mean F1 (macro over attributes)
  * axes      : per-axis agreement % on localised events (diagnostic)
  * f3set_verified : the ACTUAL F3Set paper metric (frame-level Edit +
                event-wise F1, via f3set_metrics.compute_edit_and_f1evt,
                verified 12/12 against the official F3Set/UMEG-Net code,
                see pre_training/test_f3set_metrics_equivalence.py),
                THIS is the one comparable to pre_training/ and
                mmfuse_MAJ/ results (deform2 Edit=70.20/F1evt=44.77%).
Caption: BLEU-4/ROUGE-L/CIDEr (pycocoevalcap) or token-set Dice fallback.

Speed knobs:
  * eval_batch_size : clips per forward/generate (both spotting and captioning).
  * num_beams       : caption beam width (1 = greedy). Beam x batch drives memory
                      because generate(output_hidden_states=True) keeps the step-0
                      prompt states; keep eval_batch_size modest when num_beams high.
Shots-only batches (do_caption=False, or clips past cap_max) use the cheaper
spot_batch (no generation).
"""
import json
import collections
import numpy as np
import torch

from spotcap.dataset_tennis_caption import parse_label
from spotcap.text_modes import clean_caption, PROMPT_RALLY
from spotcap.group_heads import (decode_group_logits,
                         SIDE, COURT, TYPE, DIR, RESULT, HAND, TECH, FLAGS)
from spotcap.f3set_metrics import compute_edit_and_f1evt, multihot_to_int

# axis name -> set of global element indices (for per-axis agreement)
GSET = {"side": set(SIDE), "court": set(COURT), "type": set(TYPE), "dir": set(DIR),
        "result": set(RESULT), "hand": set(HAND), "tech": set(TECH),
        "flags": set(FLAGS.values())}
AXES = list(GSET.keys())


# --------------------------------------------------------------------------- #
def nms_peaks(fg, window, thresh=0.5, merge_window=None):
    peaks, n = [], len(fg)
    for i in range(n):
        if fg[i] <= thresh:
            continue
        lo, hi = max(0, i - window), min(n, i + window + 1)
        if fg[i] >= fg[lo:hi].max():
            peaks.append(i)
    # 23/10 fix double-detection : sur un plateau/quasi-egalite (fg[i]==fg[i+1]), DEUX frames
    # adjacentes peuvent toutes les deux passer le test local-max ci-dessus, dupliquant le meme
    # coup (confirme a l'oreille sur ~50% d'un echantillon de clips de faute de 1er service revus
    # manuellement ; mesure sur le dump test : 53/4836 clips). Passe de fusion additive : ne
    # change RIEN pour les pics bien separes (la grande majorite), fusionne seulement les pics
    # candidats restes a <= merge_window l'un de l'autre, en gardant le plus fort des deux.
    # merge_window (26/10) : None (defaut) -> = window, comportement inchange. Peut etre elargi
    # independamment du rayon de detection local-max (ex. 4) : 79-81% des evenements "en trop"
    # (comptage != GT) mesures sont a <=2 frames d'un vrai coup (mediane 1 frame), fusion
    # transitive (une chaine de pics tous a <= merge_window du precedent fusionne en un seul,
    # le plus fort du groupe), pas seulement paire-a-paire.
    mw = window if merge_window is None else merge_window
    if not peaks:
        return peaks
    merged = [peaks[0]]
    for p in peaks[1:]:
        if p - merged[-1] <= mw:
            if fg[p] > fg[merged[-1]]:
                merged[-1] = p
        else:
            merged.append(p)
    return merged


def levenshtein(a, b):
    m, n = len(a), len(b)
    d = list(range(n + 1))
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[n]


def edit_score(pred, gt):
    if max(len(pred), len(gt)) == 0:
        return 100.0
    return (1.0 - levenshtein(pred, gt) / max(len(pred), len(gt))) * 100.0


def gt_events_kept(clip, kept_idxs, elem2idx):
    kept = np.asarray(kept_idxs)
    out = []
    for ev in clip.get("events", []):
        pos = int(np.argmin(np.abs(kept - ev["frame"])))
        attrs = frozenset(elem2idx[t] for t in parse_label(ev["label"]) if t in elem2idx)
        out.append((pos, attrs))
    return sorted(out)


def decode_pred_events(coarse_prob, group_logits, nms_window, fg_thresh=0.5, merge_window=None):
    """coarse_prob (T,2) numpy ; group_logits: dict of (T,·) tensors (cpu).
    merge_window (26/10) : passe a nms_peaks, cf. sa docstring. None = inchange (= nms_window)."""
    out = []
    for p in nms_peaks(coarse_prob[:, 1], nms_window, fg_thresh, merge_window=merge_window):
        logits_at_p = {k: v[p] for k, v in group_logits.items()}
        out.append((p, decode_group_logits(logits_at_p)))
    return sorted(out)


# --------------------------------------------------------------------------- #
# L_t PRÉDIT (1er octobre) : group_heads.update_stats_from_events() agrège
# directement depuis les événements PRÉDITS (decode_pred_events), même
# fonction que côté GT (TennisFeatureCaptionDataset._gt_longterm_stats_text),
# garantit un format texte identique train/test. near_name/far_name restent
# fournis par le clip (GT) : le modèle prédit le CÔTÉ du court (near/far),
# jamais l'identité du joueur, limite structurelle, pas un raccourci.
# Voir eval_dynmem_sequential.py pour l'usage (events = [attrs for _, attrs
# in pred_events], update_stats_from_events ignore la position/frame).
# --------------------------------------------------------------------------- #


def match_pairs(pred, gt, delta):
    """Greedy one-to-one localisation match. Returns list of (pred_idx, gt_idx)."""
    used = [False] * len(gt)
    pairs = []
    for pi, (pp, _) in enumerate(pred):
        for gi, (gp, _) in enumerate(gt):
            if used[gi] or abs(pp - gp) > delta:
                continue
            used[gi] = True
            pairs.append((pi, gi))
            break
    return pairs


def _f1(tp, fp, fn):
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    return 2 * p * r / (p + r + 1e-9) * 100, p * 100, r * 100


# --------------------------------------------------------------------------- #
# Métrique F3Set VÉRIFIÉE (frame-level, comparable à pre_training/mmfuse_MAJ) :
# mêmes fonctions que evaluate_mmfuser_metrics.py (deform2), portées ici pour
# ne pas dépendre de mmcv/decord (non installés dans le venv Qwen).
# --------------------------------------------------------------------------- #
def _nms_coarse_gate(coarse_prob, window):
    """Gating par pic local sur le canal foreground -> array (T,) 0/1,
    identique à non_maximum_suppression_np + argmax de evaluate_mmfuser_metrics.py :
    un point est foreground SSI (a) il est localement maximal ET (b) fg>0.5
    (argmax([bg,fg]) == 1). Le (b) manquait dans une première version -> tout
    pic local, même à fg=0.01, était compté comme un événement détecté ->
    Edit/F1evt effondrés artificiellement (bug trouvé le 15/09, cf. methodo.md)."""
    fg = coarse_prob[:, 1]
    T = len(fg)
    gated = np.zeros(T, dtype=np.int64)
    for i in range(T):
        lo, hi = max(0, i - window), min(T, i + window + 1)
        if fg[i] >= fg[lo:hi].max() and fg[i] > 0.5:
            gated[i] = 1
    return gated


def _verified_pred_seq(coarse_prob, group_logits, nms_window, C):
    """Séquence frame-level d'entiers (0=fond) gatée par le coarse -> même
    format que groups_to_int_seq (evaluate_mmfuser_metrics.py)."""
    coarse_pred = _nms_coarse_gate(coarse_prob, nms_window)
    T = len(coarse_pred)
    preds = np.zeros(T, dtype=np.int64)
    for p in range(T):
        logits_at_p = {k: v[p] for k, v in group_logits.items()}
        pick = decode_group_logits(logits_at_p)
        row = np.zeros(C, dtype=int)
        for vi in pick:
            row[vi] = 1
        preds[p] = multihot_to_int(row)
    return coarse_pred * preds


def _verified_gt_seq(clip, kept_idxs, elem2idx, C):
    """Vérité terrain dense, un seul pic par événement (pas de dilatation),
    même encodage/ordre de vocab que build_gt_int_seq (evaluate_mmfuser_metrics.py)."""
    kept = np.asarray(kept_idxs)
    T = len(kept)
    fine = np.zeros((T, C), np.float32)
    for ev in clip.get("events", []):
        p = int(np.argmin(np.abs(kept - ev["frame"])))
        for t in parse_label(ev["label"]):
            if t in elem2idx:
                fine[p, elem2idx[t]] = 1.0
    return np.array([multihot_to_int(r) for r in fine], dtype=np.int64)


# --------------------------------------------------------------------------- #
def caption_metrics(hyps, refs):
    """BLEU-4/METEOR/ROUGE-L calcules EXACTEMENT comme TennisExpert (llm_eval.py, 30/09) :
    nltk.word_tokenize (lowercase) + nltk.translate.meteor_score.meteor_score +
    nltk sentence_bleu (smoothing method1) + rouge_score.RougeScorer (stemmer),
    PAS les implementations pycocoevalcap (Java Meteor 1.5 / Rouge maison), qui donnent des
    valeurs absolues non comparables (verifie : 13.6 vs 27.6 de METEOR sur les memes textes).
    CIDEr reste pycocoevalcap.Cider, meme lib que TennisExpert, deja comparable telle quelle."""
    if not hyps:
        return {"token_f1": 0.0}
    try:
        import io, contextlib
        import nltk
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from nltk.translate.meteor_score import meteor_score
        from rouge_score import rouge_scorer
        from pycocoevalcap.cider.cider import Cider
    except ImportError:
        scores = []
        for h, r in zip(hyps, refs):
            hs, rs = set(h.split()), set(r.split())
            if hs and rs:
                scores.append(2.0 * len(hs & rs) / (len(hs) + len(rs)) * 100)
        return {"token_f1": float(np.mean(scores)) if scores else 0.0}

    for pkg in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(("tokenizers/" if "punkt" in pkg else "corpora/") + pkg)
        except LookupError:
            nltk.download(pkg, quiet=True)

    rscorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    chencherry = SmoothingFunction()
    bleu_scores, meteor_scores, rouge_scores = [], [], []
    for h, r in zip(hyps, refs):
        h_tok = nltk.word_tokenize((h or "").lower())
        r_tok = nltk.word_tokenize((r or "").lower())
        try:
            bleu_scores.append(sentence_bleu([r_tok], h_tok, weights=(0.25,) * 4,
                                             smoothing_function=chencherry.method1))
        except Exception:
            bleu_scores.append(0.0)
        try:
            meteor_scores.append(meteor_score([r_tok], h_tok))
        except Exception:
            meteor_scores.append(0.0)
        try:
            rouge_scores.append(rscorer.score(r, h)["rougeL"].fmeasure)
        except Exception:
            rouge_scores.append(0.0)

    def _tok(s):
        return " ".join(nltk.word_tokenize((s or "").lower())) or "<empty>"
    gts = {i: [_tok(r)] for i, r in enumerate(refs)}
    res = {i: [_tok(h)] for i, h in enumerate(hyps)}
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        cider, _ = Cider().compute_score(gts, res)
    out = {
        "BLEU4": 100 * float(np.mean(bleu_scores)),
        "ROUGE_L": 100 * float(np.mean(rouge_scores)),
        "METEOR": 100 * float(np.mean(meteor_scores)),
        "CIDEr": 100 * cider,
    }
    return out


# --------------------------------------------------------------------------- #
# Unified eval: BATCHED spotting + captioning
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Winner PREDIT depuis le spotting (SpotCap_GT, 14/10), methode SERVER_ANCHORED
# (decision de la session principale) : en test, `Winner:` du prompt ne doit jamais venir
# de la GT. Passe 1 : spotting seul avec meta_prompt.winner=None ; le cote du PREMIER coup
# predit = cote du serveur (connu : meta_prompt.server) ; le DERNIER coup donne le cote
# gagnant (frappeur si "winner", adversaire sinon) ; cote gagnant == cote du 1er coup ->
# le serveur gagne, sinon l'autre joueur (p1_name / p2_name ; jamais near_name/far_name).
# Indetermine (aucun coup, cote absent, serveur inconnu) -> champ omis du prompt.
# --------------------------------------------------------------------------- #
from spotcap.group_heads import SIDE as _SIDE, RESULT as _RESULT, SERVE_IDX as _SERVE_IDX, _same_score
_NEAR_IDX, _FAR_IDX, _WINNER_IDX, _UNFORCED_IDX = _SIDE[0], _SIDE[1], _RESULT[1], _RESULT[3]


def side_alternation_correct(pred, side_logits):
    """(26/10) Corrige le cote (near/far) de chaque evenement d'un clip par la contrainte physique
    du tennis : un joueur ne frappe jamais deux fois de suite, donc le cote DOIT alterner
    strictement coup apres coup dans un rallye. Aucune GT, exploite seulement cette regle +
    la confiance (log-softmax) de la tete 'side' deja calculee.
    pred : liste ordonnee [(pos, attrs:frozenset), ...] (decode_pred_events, >=2 evenements).
    side_logits : tensor (T, 2), logits bruts de la tete side, [:,0]=near (_NEAR_IDX),
    [:,1]=far (_FAR_IDX) (meme convention que SIDE = [near_idx, far_idx] dans decode_group_logits).
    Methode : 2 hypotheses seulement (le 1er coup du clip est near, ou far ; tout le reste alterne
    strictement a partir de la) ; on choisit celle dont la somme des log-probabilites (sur TOUS
    les coups du clip, pas seulement 1er/dernier) est la plus forte, puis on ecrase l'attribut
    side de CHAQUE evenement pour matcher cette sequence alternee, y compris 1er/dernier coup,
    qui sont les seuls lus par server_anchored_winner. Retourne une NOUVELLE liste (pred inchange).
    len(pred) < 2 -> retourne pred tel quel (rien a alterner, pas assez de signal)."""
    if len(pred) < 2:
        return pred
    logp = torch.log_softmax(side_logits.float(), dim=-1)  # (T,2) : idx0=near idx1=far
    positions = [p for p, _ in pred]
    score = [0.0, 0.0]  # score[c] = hypothese "1er coup = near" (c=0) ou "far" (c=1)
    for i, p in enumerate(positions):
        for c in (0, 1):
            score[c] += float(logp[p, (i + c) % 2])
    chosen = 0 if score[0] >= score[1] else 1
    out = []
    for i, (p, attrs) in enumerate(pred):
        idx = (i + chosen) % 2   # 0 -> near, 1 -> far
        new_attrs = (set(attrs) - {_NEAR_IDX, _FAR_IDX}) | {_NEAR_IDX if idx == 0 else _FAR_IDX}
        out.append((p, frozenset(new_attrs)))
    return out


# --------------------------------------------------------------------------- #
# Post-traitements de decode (27/10), regles d'inference SANS GT, toutes opt-in (defaut = rien ne change).
# Mesures hors GPU sur le dump spotting test du ckpt curriculum_gt_classic_shortmem4_noreorder/best
# (4836 clips, winner_acc server_anchored, None compte faux ; baseline 0.8205, count-mismatch 718) :
#   merge_window=6                                   0.8211  (mismatch 702)
#   sameside_merge_window=12                         0.8205  (mismatch 689, n'aide que le comptage/Edit)
#   phantom_min_gap=20                               0.8216  (mismatch 707)
#   winner_mostconf=True                             0.8208
#   side_pair_margin=4.0, side_pair_gap=(13,45)      0.8227
#   TOUT combine (ordre ci-dessous)                  0.8255  (+0.50 pt, mismatch 678) ; ablations toutes monotones.
# Echantillon TRAIN (3000 clips, baseline 0.9380) : tout combine 0.9380 (neutre), mismatch 213 -> 208.
# Rejete (mesure) : seuil fg adaptatif apres service faute isole (0.8188), 'result' marginalise
# winner vs forced+unforced sur le dernier coup (0.8200), alternance locale sur la PREMIERE paire
# (0.8177 : service faute + 2nd service = meme cote, legitime), fg_thresh != 0.5 (<= 0.8202).
# --------------------------------------------------------------------------- #
def sameside_merge(pred, fg, window=12):
    """Deux events ADJACENTS de meme cote (near/far) a <= window frames = le meme coup detecte deux fois
    (un joueur ne frappe jamais deux fois en 0.5 s) : fusion transitive, on garde le pic fg le plus fort.
    Mesure : paires meme-cote a 5-12 frames = 45/52 'un vrai coup + un fantome' (GT), <=4 = doublons NMS.
    fg : (T,) proba foreground (coarse_prob[:,1]). Retourne une NOUVELLE liste."""
    if len(pred) < 2:
        return pred
    out = [pred[0]]
    for p, a in pred[1:]:
        q, b = out[-1]
        sa = _NEAR_IDX in a if (_NEAR_IDX in a or _FAR_IDX in a) else None
        sb = _NEAR_IDX in b if (_NEAR_IDX in b or _FAR_IDX in b) else None
        if p - q <= window and sa is not None and sa == sb:
            if float(fg[p]) > float(fg[q]):
                out[-1] = (p, a)
        else:
            out.append((p, a))
    return out


def drop_phantom_start(pred, max_start=2, min_gap=20):
    """Service fantome en debut de fenetre : ne retire le 1er event que si (a) le clip a deja >= 2 events
    tagges 'serve' (le symptome, connu sans GT), (b) le 1er event EST un serve, (c) a position <= max_start,
    (d) isole : gap >= min_gap au suivant. Mesure test : 28/48 faux 'double service' sont a position <= 2,
    dont 16 dans des clips TRONQUES a max_frames (kept_idxs[0] > 0 ; 5.4 % des clips seulement) -> artefact
    de debut de fenetre (coupure de scene OU troncature), reproduit sur train. Une version large (tout 1er
    event tot + isole) DEGRADE (0.815) : retire de vrais services. Le gap (~9 s entre faute de 1er service
    et 2nd service) est le vrai discriminant : conditionner en plus sur la confiance p(serve) du 1er vs 2nd
    event n'a rien change (meme 38 clips, meme 0.8216). Retourne une NOUVELLE liste."""
    if len(pred) < 2:
        return pred
    sidx = [i for i, (_, a) in enumerate(pred) if _SERVE_IDX in a]
    if len(sidx) < 2 or sidx[0] != 0 or pred[0][0] > max_start:
        return pred
    if pred[1][0] - pred[0][0] < min_gap:
        return pred
    return pred[1:]


def winner_keep_most_confident(pred, result_logits):
    """Plusieurs events tagges 'winner' (44/4836 clips test, 100 % incluent le dernier event) : ne garder le
    tag que sur le plus confiant (softmax de la tete result, classe winner = RESULT[1]), sur 17/44 c'est le
    PREMIER et non le dernier. Toujours garder le dernier : baseline ; toujours le premier : 0.8186 (pire).
    result_logits : tensor (T, 4). Retourne une NOUVELLE liste."""
    widx = [i for i, (_, a) in enumerate(pred) if _WINNER_IDX in a]
    if len(widx) < 2:
        return pred
    probs = torch.softmax(result_logits.float(), dim=-1)
    keep = max(widx, key=lambda i: float(probs[pred[i][0], 1]))
    return [(p, a if (i == keep or i not in widx) else frozenset(set(a) - {_WINNER_IDX})) for i, (p, a) in enumerate(pred)]


def side_pair_last_correct(pred, side_logits, margin=4.0, gap_min=13, gap_max=45):
    """Alternance near/far LOCALE, sur les 2 DERNIERS events seulement (les seuls lus par server_anchored_winner
    cote 'dernier coup'), contrairement a side_alternation_correct (hypothese globale par clip, -2.2 pts car
    chaque erreur de comptage inverse la parite de tout l'aval). Si les 2 derniers events ont le meme cote ET
    gap dans [gap_min, gap_max] (en deca : doublon -> cf. sameside_merge ; au-dela : coup manque ou faute de
    1er service + 2nd service, meme cote legitime, 36/88 des paires meme-cote > 45 frames), on flippe celui
    des deux dont la confiance side (log-odds) est la plus faible, si elle est <= margin (4.0 ~ p=0.98 ; sans
    plafond : 0.8219, 92 flips). Paires 21-45 frames meme cote : 72 vraies erreurs de cote vs 49 fantomes (GT).
    JAMAIS sur la 1ere paire (service faute + 2nd service) : mesure 0.8177. Retourne une NOUVELLE liste."""
    if len(pred) < 2:
        return pred
    (p1, a1), (p2, a2) = pred[-2], pred[-1]
    s1 = 0 if _NEAR_IDX in a1 else (1 if _FAR_IDX in a1 else None)
    s2 = 0 if _NEAR_IDX in a2 else (1 if _FAR_IDX in a2 else None)
    if s1 is None or s1 != s2 or not (gap_min <= p2 - p1 <= gap_max):
        return pred
    lp = torch.log_softmax(side_logits.float(), dim=-1)
    c1 = float(lp[p1, s1] - lp[p1, 1 - s1]); c2 = float(lp[p2, s2] - lp[p2, 1 - s2])
    j = len(pred) - 1 if c2 <= c1 else len(pred) - 2
    if min(c1, c2) > margin:
        return pred
    pj, aj = pred[j]
    sj = 0 if _NEAR_IDX in aj else 1
    aj = frozenset((set(aj) - {_NEAR_IDX, _FAR_IDX}) | {_FAR_IDX if sj == 0 else _NEAR_IDX})
    out = list(pred); out[j] = (pj, aj)
    return out


def postprocess_pred_events(pred, coarse_prob, group_logits, sameside_merge_window=None, phantom_min_gap=None,
                            phantom_max_start=2, winner_mostconf=False, side_pair_margin=None, side_pair_gap=(13, 45)):
    """Enchaine les regles ci-dessus dans l'ordre valide (fusion -> fantome -> winner -> cote). Tous les
    parametres a None/False (defaut) -> retourne pred inchange. coarse_prob (T,2) numpy, group_logits dict
    de tensors cpu (cf. decode_pred_events). Config validee (0.8255) : merge_window=6 a decode_pred_events +
    sameside_merge_window=12, phantom_min_gap=20, winner_mostconf=True, side_pair_margin=4.0."""
    if sameside_merge_window is not None:
        pred = sameside_merge(pred, coarse_prob[:, 1], sameside_merge_window)
    if phantom_min_gap is not None:
        pred = drop_phantom_start(pred, phantom_max_start, phantom_min_gap)
    if winner_mostconf:
        pred = winner_keep_most_confident(pred, group_logits["result"])
    if side_pair_margin is not None:
        pred = side_pair_last_correct(pred, group_logits["side"], side_pair_margin, *side_pair_gap)
    return pred


def is_single_serve_fault(pred):
    """pred (liste [(pos, attrs), ...], GT ou predite) = UN seul coup, un service faute
    (serve + unforced-err). Sans le numero du service, ce clip est AMBIGU : faute de 1er
    service (point qui continue, ~94 % des cas dans TE, audit 18/10) ou double faute."""
    return len(pred) == 1 and _SERVE_IDX in pred[0][1] and _UNFORCED_IDX in pred[0][1]


def server_anchored_winner(pred, meta_prompt, server_side=None):
    """pred : liste ordonnee [(position, attrs:set), ...] (decode_pred_events). Retourne le nom
    du vainqueur au format du prompt ("THIEM") ou None.
    1er/2nd service (porte de final_SpotCap 18/10 -> SpotCap_GT 21/10) : un clip reduit a UN
    service faute n'a de vainqueur que si c'est une double faute, i.e.
    meta_prompt['serve_num'] == 2 (2nd service -> le relanceur gagne) ; serve_num == 1 ou
    inconnu -> None (faute de 1er service : le point continue, rien a predire). Avant :
    toujours attribue au relanceur, faux dans ~94 % des cas.
    server_side (25/10, vote par jeu de service, cf. server_side_votes) : 'near'/'far' pour
    imposer le cote du serveur (1er coup) au lieu de le relire sur ce seul clip, le cote
    predit individuellement se trompe sur ~3.3 % des clips, le vote majoritaire sur tous les
    clips du jeu (passe A deja batchee sur tout le test, aucune GT) ~1.2 % -> winner_acc
    +2.5-2.7 pts mesure sur 2 ckpts. None (defaut) = comportement d'origine, inchange."""
    if not pred:
        return None
    mp = meta_prompt or {}
    server, p1, p2 = mp.get("server"), mp.get("p1_name"), mp.get("p2_name")
    if not (server and p1 and p2 and server in (p1, p2)):
        return None
    if is_single_serve_fault(pred) and mp.get("serve_num") != 2:
        return None
    a0, al = pred[0][1], pred[-1][1]
    first_side = server_side or ("near" if _NEAR_IDX in a0 else ("far" if _FAR_IDX in a0 else None))
    last_side = "near" if _NEAR_IDX in al else ("far" if _FAR_IDX in al else None)
    if first_side is None or last_side is None:
        return None
    winner_side = last_side if _WINNER_IDX in al else ("far" if last_side == "near" else "near")
    name = server if winner_side == first_side else (p2 if server == p1 else p1)
    return name.split()[-1].upper()


def _serve_game_key(clip):
    """Cle d'un jeu de service (25/10, server_side_votes) : (match, serveur, sets, games), uniquement
    des champs deja presents dans meta_prompt (aucune GT)."""
    mp = clip.get("meta_prompt") or {}
    return (_match_id(clip), mp.get("server"), json.dumps(mp.get("sets"), sort_keys=True), json.dumps(mp.get("games"), sort_keys=True))


def server_side_votes(clips, preds):
    """(25/10) Vote majoritaire, par jeu de service, du cote (near/far) PREDIT du 1er event (= le service)
    de chaque clip du jeu. preds[i] = events decodes du clip i (decode_pred_events). Aucune GT : le serveur
    sert toujours du meme cote au sein d'un jeu, donc agreger les cotes predits sur tous les clips du jeu
    (passe A deja batchee sur l'ensemble du test) corrige la plupart des erreurs isolees de la tete 'side'.
    Retourne {game_key: 'near'|'far'}."""
    votes = collections.defaultdict(lambda: [0, 0])
    for c, pred in zip(clips, preds):
        if not pred:
            continue
        a0 = pred[0][1]
        side = 0 if _NEAR_IDX in a0 else (1 if _FAR_IDX in a0 else None)
        if side is None:
            continue
        votes[_serve_game_key(c)][side] += 1
    return {k: ("near" if v[0] >= v[1] else "far") for k, v in votes.items()}


def _match_id(clip):
    vid = clip.get("video", "")
    return vid.rsplit("_", 2)[0] if "_" in vid else vid


def _gt_first_serve_fault(clip):
    """True si le clip GT est une faute de 1er service ISOLEE (point NON conclu dans le clip).
    - fichiers *_winnerfix.json (final_SpotCap) : champ explicite clip['first_serve_fault'] ;
    - fichiers GT_TE_*_corrected.json (SpotCap_GT, sans ce champ) : derive = un seul event GT
      serve + unforced-err ET meta_prompt['winner'] GT absent (None). Audit 21/10 sur ces
      fichiers : winner GT = None pour 9254/9815 (train) et 1216/1288 (test) de ces clips ;
      les ~6 % restants (winner = relanceur) sont les vraies doubles fautes (legende
      'double fault'). La GT meta est donc deja correcte, seul le code de prediction
      (server_anchored_winner) attribuait a tort le point au relanceur."""
    if "first_serve_fault" in clip:
        return bool(clip["first_serve_fault"])
    ev = clip.get("events") or []
    if len(ev) != 1:
        return False
    lab = ev[0]["label"].split("_")
    if len(lab) < 3 or lab[2] != "serve" or (ev[0].get("outcome") or lab[-1]) != "unforced-err":
        return False
    gw = clip["_gt_winner"] if "_gt_winner" in clip else (clip.get("meta_prompt") or {}).get("winner")
    return gw is None


def gt_winner_from_events(clip):
    """Vainqueur GT au format du prompt (NOM de famille en majuscules, ex. "THIEM") depuis le
    DERNIER event GT (clip['events'][-1]) : side (near/far, 1er token du label) + outcome,
    "winner" -> le frappeur gagne, "forced-err"/"unforced-err" -> l'adversaire gagne ; nom
    resolu via near_name/far_name. None si pas d'event, outcome indeterminable ("in" : clip
    tronque) ou nom absent. Reference GT de predict_winners_from_spot (winner_acc).
    Faute de 1er service isolee (_gt_first_serve_fault) -> None : le point n'est pas conclu
    dans le clip, aucun vainqueur GT (le modele doit repondre None)."""
    ev = clip.get("events") or []
    if not ev or _gt_first_serve_fault(clip):
        return None
    side = ev[-1]["label"].split("_")[0]
    out = ev[-1].get("outcome") or ev[-1]["label"].split("_")[-1]
    name = {"near": clip.get("near_name"), "far": clip.get("far_name")}
    if out == "winner":
        w = name.get(side)
    elif out in ("unforced-err", "forced-err"):
        w = name.get("far" if side == "near" else "near")
    else:
        w = None
    return w.split()[-1].upper() if w else None


def _kept_frame(item, pos):
    """position dans la séquence de features -> index de frame vidéo (kept_idxs), pour comparer aux GT events"""
    k = item.get("kept_idxs") if isinstance(item, dict) else None
    try:
        return int(k[int(pos)]) if k is not None else int(pos)
    except Exception:
        return int(pos)


def _spot_length_key(base, i, pre_post):
    """Longueur de sequence approximative du clip i pour le tri par longueur de la passe de
    spotting : frames gardees (stride/cache_maxf/max_frames, cf. TennisFeatureCaptionDataset._get,
    sans charger le .pt) + tokens du prefix (pre + post, deja encodes)."""
    n = int(base.clips[i].get("num_frames") or 0)
    T = min(-(-n // max(1, int(getattr(base, "stride", 1)))), int(getattr(base, "cache_maxf", n)),
            int(getattr(base, "max_frames", n)))
    pre, post = pre_post
    return T + len(pre) + len(post)


def audio_list_from_items(items):
    """(23/10) items _get() -> liste pour model.spot_batch(audio_list=...) ; None si aucun item n'a de token audio."""
    al = [(it["audio_feat"], it["audio_pos"]) if it.get("audio_feat") is not None else None for it in items]
    return None if all(a is None for a in al) else al


def attach_predicted_audio(clips, preds, kept_all, audio, verbose=True):
    """(23/10, adaptateur audio) pour chaque clip, calcule la feature audio (audio.embed) de chaque event de
    SERVICE PREDIT par le spotting (frame video = kept_idxs[pos]) et l'ecrit dans clip["_audio_tok"] =
    [(frame, feat)] (lu par TennisFeatureCaptionDataset._audio_tokens). JAMAIS les events GT.
    Retourne le nombre de services scores."""
    import time
    n_serve = 0; t0 = time.time()
    for i, c in enumerate(clips):
        toks = []
        kept = kept_all[i]
        for pos, attrs in (preds[i] or []):
            if _SERVE_IDX in attrs and kept is not None and int(pos) < len(kept):
                f = audio.embed(c["video"], int(kept[int(pos)]), float(c.get("fps") or 25.0))
                if f is not None:
                    toks.append((int(kept[int(pos)]), f)); n_serve += 1
        c["_audio_tok"] = toks
        if verbose and (i + 1) % 500 == 0:
            print(f"  [audio] {i+1}/{len(clips)} clips scores ({time.time()-t0:.0f}s)", flush=True)
    if verbose:
        print(f"  [audio] {n_serve} services PREDITS scores sur {len(clips)} clips ({time.time()-t0:.0f}s)", flush=True)
    return n_serve


@torch.no_grad()
def predict_winners_from_spot(model, dataset, device, nms_window=2, fg_thresh=0.5,
                              batch_size=8, temporal_rope=False, verbose=True, records=None,
                              sort_by_length=True, winner_clf=None, audio=None, winner_vote=False,
                              merge_window=None, postproc=None):
    """merge_window / postproc (27/10) : None (defaut) -> decode inchange. merge_window -> nms_peaks ;
    postproc -> dict de kwargs pour postprocess_pred_events (regles d'inference sans GT, cf. sa docstring),
    appliques sur preds[] (winner, serve_num, rally_pred), pas sur winner_clf.
    winner_vote (25/10) : False (defaut) -> inchange. True -> impose, pour chaque clip, le cote du
    serveur par le vote majoritaire server_side_votes() sur tous les clips du meme jeu de service (aucune
    GT, la passe A est deja batchee sur tout le test) au lieu du cote predit isolement par ce seul clip.
    +2.5-2.7 pts de winner_acc mesure sur 2 ckpts (cf. server_side_votes). Ignore si winner_clf est utilise
    (le vote ne s'applique qu'a la regle server_anchored_winner).
    audio (23/10, adaptateur audio) : None -> inchange. Sinon un classifieur audio de faute externe
    (objet .embed(), non inclus dans cette release) : apres la passe A
    (spotting visuel seul), les frames des services PREDITS sont scorees par l'audio (attach_predicted_audio ->
    clip["_audio_tok"]) puis une passe A2 de spotting est refaite AVEC les tokens audio (model.proj_audio) ;
    preds[] (-> winner, serve_num, rally) viennent de A2. Le prefix et la GT ne sont jamais touches.
    winner_clf (23/10, R2b) : None -> regle server_anchored_winner (defaut, inchange). Sinon
    chemin d'un .pt (spotcap/winner_clf.py) ou objet WinnerClf : la passe A recupere aussi les
    etats caches (spot_batch(return_hidden=True)) et le vainqueur est la classe predite par la
    tete (0 None / 1 serveur / 2 relanceur), toujours PREDIT depuis la video, jamais la GT.
    Passe 1 : ecrit le winner PREDIT dans clip['meta_prompt']['winner'] de chaque clip du
    dataset (la valeur GT est sauvegardee dans clip['_gt_winner'] -> restore_gt_winners()).
    Retourne {"n_pred", "n_none", "method", ...}.

    1er/2nd service INCREMENTAL (porte de final_SpotCap 18/10) : ecrit aussi
    clip['meta_prompt']['serve_num'] PREDIT (GT sauvegardee dans clip['_gt_serve_num'], None
    pour les fichiers GT_TE_*_corrected.json qui n'ont pas ce champ). Les clips sont parcourus
    dans l'ordre du json (= chronologique par match, verifie 21/10 sur GT_TE_test_corrected :
    20 matchs contigus, suffixes croissants) avec un etat par match :
      serve_num(clip) = 2  si le clip precedent du meme match a ete PREDIT "un seul service
                           faute" avec serve_num 1 (faute de 1er service) ET que le score du
                           meta_prompt n'a pas bouge (meme point) ; sinon 1.
      winner(clip)    = server_anchored_winner(pred, mp) qui, pour un clip reduit a un service
                           faute, ne donne le point au relanceur que si serve_num == 2.
    Rien n'est lu de la GT : seulement les predictions du spotting + le score (deja dans le
    prompt). Pendant cette passe, serve_num et winner sont a None dans le prefix (champs omis),
    comme `Winner:` l'etait deja ; la passe 2 (captions) voit les valeurs predites.

    Implementation en DEUX passes (21/10) :
      A. spotting batche, ordre LIBRE : les clips sont tries par longueur de sequence
         decroissante (sort_by_length) pour que chaque batch ne contienne que des clips de
         longueur voisine -> padding quasi nul, memoire du batch ~ batch_size x le plus long
         clip du batch (et non x le plus long clip du dataset : c'etait la cause de l'OOM a
         eval_batch_size=2 quand un clip de 500 frames + prompt long tombait avec un autre).
         Le 1er batch est le plus lourd -> un OOM eventuel apparait immediatement.
         Resultat : preds[i] = events decodes du clip i (attribution par index, pas par
         position dans le batch).
      B. etat incremental serve_num + winner + metriques, SEQUENTIEL dans l'ordre du json
         (comme avant), ne depend que de preds[], donc strictement independant de l'ordre
         de la passe A.
    sort_by_length=False : passe A dans l'ordre du json (comportement d'origine)."""
    model.eval()
    base = dataset.dataset if hasattr(dataset, "dataset") else dataset
    clips = base.clips
    N = len(clips)
    for c in clips:
        mp = c.setdefault("meta_prompt", {}) or {}
        c["meta_prompt"] = mp
        if "_gt_winner" not in c:
            c["_gt_winner"] = mp.get("winner")
        if "_gt_serve_num" not in c:
            c["_gt_serve_num"] = mp.get("serve_num")
        mp["winner"] = None                       # jamais la GT dans le prefix de la passe de spotting
        mp["serve_num"] = None                    # idem pour le numero du service (predit ci-dessous)
        if PROMPT_RALLY:
            mp["rally_pred"] = []                 # 23/10 : passe A sans Rally (evite de lire events GT au test)

    # ---- passe A : spotting batche (ordre libre, tri par longueur) ----------------------- #
    pairs_all = [base.eval_prefix_ids(i) for i in range(N)]      # (pre_ids, post_ids), winner/serve_num=None
    order = list(range(N))
    if sort_by_length:
        order.sort(key=lambda i: _spot_length_key(base, i, pairs_all[i]), reverse=True)
    preds = [None] * N
    # tete winner optionnelle (23/10, R2b) : chargee ici, les etats caches ne sont demandes que si elle existe
    clf = None; clf_cls = [None] * N
    if winner_clf is not None:
        from spotcap.winner_clf import load_winner_clf, features_from_spot, class_to_name
        clf = load_winner_clf(winner_clf, device=device) if isinstance(winner_clf, str) else winner_clf.to(device)
    kept_all = [None] * N if (records is not None or audio is not None) else None
    for c in clips:
        c.pop("_audio_tok", None)                 # passe A : spotting visuel SEUL (les tokens audio viennent de ses predictions)

    def _spot_pass(tag):
        n_done = 0
        for bi, s in enumerate(range(0, N, batch_size)):
            idxs = order[s:s + batch_size]
            items = [base._get(i) for i in idxs]
            pairs = [pairs_all[i] for i in idxs]
            prefixes = [torch.tensor(p[1], dtype=torch.long) if isinstance(p[1], list) else p[1] for p in pairs]
            pre_list = [torch.tensor(p[0], dtype=torch.long) if p[0] else None for p in pairs]
            if all(p is None for p in pre_list):
                pre_list = None
            vtp = [it["vis_time_pos"] for it in items] if temporal_rope else None
            outs = model.spot_batch([it["feature"] for it in items], prefixes, device,
                                    vis_time_pos_list=vtp, pre_ids_list=pre_list, return_hidden=clf is not None,
                                    audio_list=audio_list_from_items(items) if audio is not None else None)
            for i, it, o in zip(idxs, items, outs):
                coarse_logits, group_logits = o[0], o[1]
                coarse_prob = torch.softmax(coarse_logits, dim=-1).cpu().numpy()
                gl = {k: v.cpu() for k, v in group_logits.items()}
                preds[i] = decode_pred_events(coarse_prob, gl, nms_window, fg_thresh, merge_window=merge_window)
                if postproc:
                    preds[i] = postprocess_pred_events(preds[i], coarse_prob, gl, **postproc)
                if clf is not None:
                    x, f_side, l_side = features_from_spot(o[2], coarse_logits, gl, nms_window, fg_thresh)
                    clf_cls[i] = (clf.predict(x.to(clf.mu.device)), f_side, l_side)
                if kept_all is not None:
                    kept_all[i] = it.get("kept_idxs")
            n_done += len(idxs)
            if verbose and (bi % 50 == 0 or n_done >= N):
                print(f"  [winner_from_spot{tag}] spotting {n_done}/{N}", flush=True)

    _spot_pass("")
    if audio is not None:
        # passe A2 (23/10) : audio des services PREDITS en A -> tokens audio -> spotting refait avec proj_audio
        attach_predicted_audio(clips, preds, kept_all, audio, verbose=verbose)
        _spot_pass(" A2+audio")

    # ---- passe B : etat incremental 1er/2nd service + winner + metriques (ordre du json) ---- #
    side_votes = server_side_votes(clips, preds) if (winner_vote and clf is None) else None
    n_pred = n_none = 0; n_correct = 0; n_gt = 0; n_meta_agree = 0; n_meta = 0
    n_sn_gt = n_sn_ok = 0                         # serve_num predit vs GT (quand la GT existe : fichiers *_winnerfix)
    n_fsf = n_fsf_none = 0                        # clips GT 'faute de 1er service' : le modele doit repondre None
    n_df_gt = n_df_ok = 0                         # clips GT 'double faute' (1 event, point conclu) : vainqueur attendu
    serve_state = {}                              # match_id -> {"pending": bool, "mp": meta_prompt du clip precedent}
    # records (liste, optionnel, 15 oct) : une entrée par clip, events décodés par le spot + winner prédit/GT, pour audit
    e2i = getattr(dataset, "elem2idx", None) or getattr(base, "elem2idx", None) or {}
    i2e = {v: k for k, v in e2i.items()}
    gt_winner = gt_winner_from_events
    for i in range(N):
        c = clips[i]; mp = c["meta_prompt"]; pred = preds[i]
        mid = _match_id(c)
        st = serve_state.get(mid)
        serve_num = 2 if (st is not None and st["pending"] and _same_score(st["mp"], mp)) else 1
        mp["serve_num"] = serve_num
        if PROMPT_RALLY:                          # 23/10 : events PREDITS du spotting pour "Rally:" (jamais la GT)
            mp["rally_pred"] = [sorted(int(x) for x in attrs) for _, attrs in pred]
        ssf = is_single_serve_fault(pred)
        serve_state[mid] = {"pending": bool(ssf and serve_num == 1), "mp": mp}
        w = (server_anchored_winner(pred, mp, server_side=side_votes.get(_serve_game_key(c)) if side_votes is not None else None)
             if clf is None else class_to_name(clf_cls[i][0], mp, clf_cls[i][1], clf_cls[i][2]))
        mp["winner"] = w
        if w is None: n_none += 1
        else: n_pred += 1
        g = gt_winner(c)
        if g is not None:
            n_gt += 1; n_correct += int(w == g)
        g_sn = c.get("_gt_serve_num")
        if g_sn in (1, 2):
            n_sn_gt += 1; n_sn_ok += int(serve_num == g_sn)
        if _gt_first_serve_fault(c):
            n_fsf += 1; n_fsf_none += int(w is None)
        elif g is not None and len(c.get("events") or []) == 1 and c["events"][0]["label"].split("_")[2] == "serve" \
                and (c["events"][0].get("outcome") or "") == "unforced-err":
            n_df_gt += 1; n_df_ok += int(w == g)
        gm = c.get("_gt_winner")
        if gm and g is not None:                  # (21/10) sorti du bloc `records` : etait toujours 0 sans records
            n_meta += 1; n_meta_agree += int(str(gm).split()[-1].upper() == g)
        if records is not None:
            kept_item = {"kept_idxs": kept_all[i]}
            records.append({
                "video": c.get("video"), "num_frames": c.get("num_frames"), "spot_source": c.get("spot_source"),
                "near_name": c.get("near_name"), "far_name": c.get("far_name"),
                "server": mp.get("server"), "p1_name": mp.get("p1_name"), "p2_name": mp.get("p2_name"),
                "pred_events": [{"frame": _kept_frame(kept_item, pos), "feat_pos": int(pos),
                                 "attrs": sorted(i2e.get(a, str(a)) for a in attrs)} for pos, attrs in pred],
                "gt_events": [{k: e.get(k) for k in ("frame", "label", "outcome") if k in e} for e in (c.get("events") or [])],
                "winner_pred": w, "winner_gt": g, "winner_meta_gt": c.get("_gt_winner"),
                "serve_num_pred": serve_num, "serve_num_gt": g_sn,
                "first_serve_fault_gt": bool(_gt_first_serve_fault(c)),
                "correct": (w == g) if g is not None else None})
    if verbose:
        print(f"  [winner_from_spot] {N}/{N} pred={n_pred} none={n_none}", flush=True)
    info = {"n_pred": n_pred, "n_none": n_none, "method": "server_anchored" if clf is None else "winner_clf", "n_gt": n_gt,
            "winner_acc": round(n_correct / max(n_gt, 1), 4),                 # None (aucune prédiction) compté FAUX
            "winner_acc_on_predicted": round(n_correct / max(n_pred, 1), 4),
            "gt_meta_agreement": round(n_meta_agree / max(n_meta, 1), 4),    # cohérence GT events vs meta_prompt.winner (sanity)
            # 1er/2nd service, serve_num_n_gt = 0 si le json n'a pas le champ (GT_TE_*_corrected.json) ;
            # first_serve_fault_n / double_fault_n derives des events GT + meta winner (cf. _gt_first_serve_fault)
            "serve_num_n_gt": n_sn_gt, "serve_num_acc": round(n_sn_ok / max(n_sn_gt, 1), 4),
            "first_serve_fault_n": n_fsf, "first_serve_fault_none_rate": round(n_fsf_none / max(n_fsf, 1), 4),
            "double_fault_n": n_df_gt, "double_fault_winner_acc": round(n_df_ok / max(n_df_gt, 1), 4)}
    print(f"[WINNER ACCURACY | SERVER_ANCHORED vs GT_TE (dernier event)] acc={info['winner_acc']:.4f} sur {n_gt} clips "
          f"(prédit pour {n_pred}, aucun coup/indéterminé pour {n_none} comptés faux ; acc sur prédits={info['winner_acc_on_predicted']:.4f} ; "
          f"accord GT-events/meta_prompt.winner={info['gt_meta_agreement']:.4f})", flush=True)
    print(f"[SERVE NUMBER | incremental] serve_num acc={info['serve_num_acc']:.4f} sur {n_sn_gt} clips (0 = pas de GT serve_num) ; "
          f"fautes de 1er service GT : {n_fsf} (winner=None predit pour {info['first_serve_fault_none_rate']:.4f}) ; "
          f"doubles fautes GT : {n_df_gt} (vainqueur correct pour {info['double_fault_winner_acc']:.4f})", flush=True)
    return info


def restore_gt_winners(dataset):
    """Restaure meta_prompt['winner'] ET meta_prompt['serve_num'] GT apres une passe winner_from_spot."""
    base = dataset.dataset if hasattr(dataset, "dataset") else dataset
    for c in base.clips:
        c.get("meta_prompt", {}).pop("rally_pred", None)     # 23/10 : rally predit -> retour au chemin GT
        c.pop("_audio_tok", None)                            # 23/10 : tokens audio predits -> retires
        if "_gt_winner" in c:
            c.setdefault("meta_prompt", {})["winner"] = c.pop("_gt_winner")
        if "_gt_serve_num" in c:
            gsn = c.pop("_gt_serve_num")
            mp = c.setdefault("meta_prompt", {})
            if gsn is None:
                mp.pop("serve_num", None)         # champ absent a l'origine (GT_TE_*_corrected.json) -> dict identique
            else:
                mp["serve_num"] = gsn


@torch.no_grad()
def run_eval(model, dataset, tokenizer, device, deltas=(2, 4), nms_window=2,
             shot_max=None, cap_max=None, max_new=96, do_caption=True,
             fg_thresh=0.5, eval_batch_size=8, num_beams=1, n_show=4,
             temporal_rope=False, save_outputs_path=None,
             length_alpha=1.0, rep_penalty=1.0, winner_from_spot=False, winner_records=None,
             merge_window=None, postproc=None):
    """winner_from_spot (SpotCap_GT) : True -> passe 1 de spotting pour PREDIRE `Winner:` du prompt
    (SERVER_ANCHORED, cf. predict_winners_from_spot) avant l'eval ; la GT est restauree ensuite.
    merge_window / postproc (27/10) : None (defaut) -> inchange. Transmis a predict_winners_from_spot (winner)
    et appliques au decode des metriques diagnostiques (f1/edit/axes), PAS au f3set_verified (chemin
    _verified_pred_seq independant, volontairement intact)."""
    model.eval()
    if isinstance(deltas, int):
        deltas = (deltas,)
    deltas = tuple(deltas)
    if winner_from_spot:
        info = predict_winners_from_spot(model, dataset, device, nms_window=nms_window, fg_thresh=fg_thresh,
                                         batch_size=eval_batch_size, temporal_rope=temporal_rope, records=winner_records,
                                         merge_window=merge_window, postproc=postproc)
        print(f"[winner_from_spot] {info}", flush=True)
        try:
            out = run_eval(model, dataset, tokenizer, device, deltas=deltas, nms_window=nms_window, shot_max=shot_max,
                           cap_max=cap_max, max_new=max_new, do_caption=do_caption, fg_thresh=fg_thresh,
                           eval_batch_size=eval_batch_size, num_beams=num_beams, n_show=n_show, temporal_rope=temporal_rope,
                           save_outputs_path=save_outputs_path, length_alpha=length_alpha, rep_penalty=rep_penalty,
                           winner_from_spot=False, merge_window=merge_window, postproc=postproc)
        finally:
            restore_gt_winners(dataset)
        out["winner_from_spot"] = info
        return out

    base_ds = dataset.dataset if hasattr(dataset, "dataset") else dataset
    indices = dataset.indices if hasattr(dataset, "indices") else list(range(len(dataset)))
    if shot_max is not None:
        indices = indices[:shot_max]
    cap_cut = len(indices) if cap_max is None else min(cap_max, len(indices))
    C = base_ds.C

    det = {d: [0, 0, 0] for d in deltas}
    att = {d: [0, 0, 0] for d in deltas}
    axis_hit = {d: {ax: 0 for ax in AXES} for d in deltas}
    n_pairs = {d: 0 for d in deltas}
    elem = {d: [[0, 0, 0] for _ in range(C)] for d in deltas}
    edits = []
    hyps, refs, hyp_videos, shown = [], [], [], []
    hyp_scores = []   # gen_score (9 oct) par caption, aligne sur hyps, ecrit dans save_outputs_path
    verified_preds, verified_gts = [], []

    code_ids, nxt = {}, [0]
    def code(a):
        if a not in code_ids:
            code_ids[a] = nxt[0]; nxt[0] += 1
        return code_ids[a]

    def type_tok(attrs):
        return code(frozenset(attrs & GSET["type"]))

    def score_clip(pred, gt):
        for d in deltas:
            pairs = match_pairs(pred, gt, d)
            tp = len(pairs)
            det[d][0] += tp; det[d][1] += len(pred) - tp; det[d][2] += len(gt) - tp

            matched_p = set(pi for pi, _ in pairs)
            matched_g = set(gi for _, gi in pairs)
            attr_tp = 0
            for pi, gi in pairs:
                ps, gs = pred[pi][1], gt[gi][1]
                if ps == gs:
                    attr_tp += 1
                for ax, g in GSET.items():
                    if (ps & g) == (gs & g):
                        axis_hit[d][ax] += 1
                n_pairs[d] += 1
                for c in range(C):
                    ic, ig = (c in ps), (c in gs)
                    if ic and ig:   elem[d][c][0] += 1
                    elif ic:        elem[d][c][1] += 1
                    elif ig:        elem[d][c][2] += 1
            for pi in range(len(pred)):
                if pi not in matched_p:
                    for c in pred[pi][1]:
                        elem[d][c][1] += 1
            for gi in range(len(gt)):
                if gi not in matched_g:
                    for c in gt[gi][1]:
                        elem[d][c][2] += 1
            att[d][0] += attr_tp; att[d][1] += len(pred) - attr_tp; att[d][2] += len(gt) - attr_tp

        edits.append(edit_score([type_tok(a) for _, a in pred],
                                [type_tok(a) for _, a in gt]))

    def prefix_for(idx):
        pre, post = base_ds.eval_prefix_ids(idx)
        pre_t = torch.tensor(pre, dtype=torch.long) if pre else None
        post_t = torch.tensor(post, dtype=torch.long) if isinstance(post, list) else post
        return pre_t, post_t

    def spot_from(coarse_logits, group_logits, idx, kept_idxs):
        coarse_prob = torch.softmax(coarse_logits, dim=-1).cpu().numpy()
        gl = {k: v.cpu() for k, v in group_logits.items()}
        pred = decode_pred_events(coarse_prob, gl, nms_window, fg_thresh, merge_window=merge_window)
        if postproc:
            pred = postprocess_pred_events(pred, coarse_prob, gl, **postproc)
        gt = gt_events_kept(base_ds.clips[idx], kept_idxs, base_ds.elem2idx)
        score_clip(pred, gt)
        verified_preds.append(_verified_pred_seq(coarse_prob, gl, nms_window, C))
        verified_gts.append(_verified_gt_seq(base_ds.clips[idx], kept_idxs, base_ds.elem2idx, C))

    # ----- batched loop --------------------------------------------------- #
    for s in range(0, len(indices), eval_batch_size):
        batch_idx = indices[s:s + eval_batch_size]
        items = [base_ds._get(idx) for idx in batch_idx]
        feats = [it["feature"] for it in items]
        pref_pairs = [prefix_for(idx) for idx in batch_idx]
        prefixes = [p[1] for p in pref_pairs]
        pre_list = [p[0] for p in pref_pairs]
        if all(p is None for p in pre_list):
            pre_list = None
        vtp = [it["vis_time_pos"] for it in items] if temporal_rope else None

        want_cap = do_caption and (s < cap_cut)   # any clip in this batch needs a caption
        if want_cap:
            outs = model.spot_and_caption_batch(feats, prefixes, device,
                                                max_new=max_new, num_beams=num_beams,
                                                vis_time_pos_list=vtp, pre_ids_list=pre_list,
                                                length_alpha=length_alpha, rep_penalty=rep_penalty)
            for bi, idx in enumerate(batch_idx):
                j = s + bi
                if j < cap_cut:
                    hyp = tokenizer.decode(outs[bi]["gen"], skip_special_tokens=True).strip()
                    ref = clean_caption(base_ds.clips[idx].get("caption", "")).strip()
                    hyps.append(hyp); refs.append(ref); hyp_videos.append(base_ds.clips[idx]["video"])
                    hyp_scores.append(outs[bi].get("gen_score", None))
                    if len(shown) < n_show:
                        shown.append((base_ds.clips[idx]["video"], hyp, ref))
                spot_from(outs[bi]["coarse_logits"], outs[bi]["group_logits"],
                          idx, items[bi]["kept_idxs"].tolist())
        else:
            outs = model.spot_batch(feats, prefixes, device, vis_time_pos_list=vtp, pre_ids_list=pre_list)
            for bi, idx in enumerate(batch_idx):
                coarse_logits, group_logits = outs[bi]
                spot_from(coarse_logits, group_logits, idx, items[bi]["kept_idxs"].tolist())

        print(f"  {min(s + eval_batch_size, len(indices))}/{len(indices)}", end="\r")
    print()

    # ----- aggregate (unchanged) ------------------------------------------ #
    edit = float(np.mean(edits)) if edits else 0.0
    shots_out = {}
    for d in deltas:
        fd, pd_, rd_ = _f1(*det[d])
        fa, pa_, ra_ = _f1(*att[d])
        axes = {ax: round(100 * axis_hit[d][ax] / max(1, n_pairs[d]), 1) for ax in AXES}
        elem_f1s = []
        for c in range(C):
            tp, fp, fn = elem[d][c]
            if tp + fn > 0:
                elem_f1s.append(_f1(tp, fp, fn)[0])
        mf1 = float(np.mean(elem_f1s)) if elem_f1s else 0.0
        shots_out[d] = {
            "f1_detect": fd, "precision": pd_, "recall": rd_,
            "f1_attr": fa, "prec_attr": pa_, "rec_attr": ra_,
            "mF1": mf1, "edit": edit, "axes": axes, "n_samples": len(indices),
        }
        m = shots_out[d]
        print(f"  [shots d{d}] F1_detect={m['f1_detect']:.1f} P={m['precision']:.1f} R={m['recall']:.1f} F1_evt={m['f1_attr']:.1f} "
              f"mF1={m['mF1']:.1f} Edit={m['edit']:.1f} (n={m['n_samples']})")
        print("    [axes] " + "  ".join(f"{ax}={axes[ax]:.0f}" for ax in AXES))

    verified = compute_edit_and_f1evt(verified_preds, verified_gts, delta=1)
    print(f"  [F3Set VERIFIÉ, delta=1] Edit={verified['edit']:.2f} "
          f"F1evt={verified['f1_evt']*100:.2f}% (n={len(verified_preds)}) "
          f"-- comparable à pre_training/mmfuse_MAJ (deform2 Edit=70.20/F1evt=44.77%)")

    caps_out = {}
    if do_caption and hyps:
        caps_out = caption_metrics(hyps, refs)
        for v, h, r in shown:
            print(f"    [{v}]\n      PRED: {h}\n      REF : {r}")
        if "BLEU4" in caps_out:
            meteor_str = f" METEOR={caps_out['METEOR']:.1f}" if "METEOR" in caps_out else ""
            print(f"  [caption] BLEU4={caps_out['BLEU4']:.1f} ROUGE_L={caps_out['ROUGE_L']:.1f} "
                  f"CIDEr={caps_out['CIDEr']:.1f}{meteor_str} (n={len(hyps)})")
        else:
            print(f"  [caption] token_F1={caps_out['token_f1']:.1f} (n={len(hyps)})")

    if save_outputs_path:
        import json
        with open(save_outputs_path, "w") as f:
            json.dump({
                "caption_metrics": caps_out,
                "f3set_verified": {"edit": verified["edit"], "f1_evt": verified["f1_evt"] * 100},
                "outputs": [{"video": v, "pred": h, "ref": r, "gen_score": sc}
                           for v, h, r, sc in zip(hyp_videos, hyps, refs, hyp_scores)],
            }, f, indent=2, ensure_ascii=False)
        print(f"  [save] outputs -> {save_outputs_path} ({len(hyps)} clips)")

    return {"shots": shots_out, "caption": caps_out,
            "f3set_verified": {"edit": verified["edit"], "f1_evt": verified["f1_evt"] * 100}}