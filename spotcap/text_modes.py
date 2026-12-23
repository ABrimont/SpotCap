"""
text_modes.py
Utilities to construct the text prefix and manage caption cleaning and history.
Used dynamically by TennisFeatureCaptionDataset.
"""
import os
import random

# Test (6 oct) : ajoute Winner/Server de chaque point passe dans S_t, en plus du score.
# Desactive par defaut (HIST_WINNER_SERVER=1 pour l'activer), un ckpt entraine sans ce
# champ ne doit jamais etre evalue avec, et inversement (mismatch de prompt).
HIST_WINNER_SERVER = os.environ.get("HIST_WINNER_SERVER") == "1"

# Test (7 oct) : reordonne la sequence pour que la video COURANTE arrive juste avant
# sa propre description, au lieu d'etre collee au tout debut devant un bloc entier
# d'historique qui ne la concerne pas (cf. model_qwen._pack_visual_prompt : l'ordre
# etait jusqu'ici TOUJOURS [video][texte], video du point courant en premier, puis
# L_t + "[prev - N]"*k + consigne, rien ne distinguait "avant" de "maintenant", et
# la video etait separee de sa propre metadonnee par tout le bloc d'historique).
# Avec REORDER_VISUAL=1 : build_prefix/build_prefix_dynmem inserent VIS_MARKER a
# l'endroit ou la video doit s'intercaler (apres l'historique texte, avant le tag
# "[current point]" + la consigne) ; _encode_prefix_split() (dataset) et
# model_qwen._pack_visual_prompt_split() font le reste. Renomme aussi les etiquettes
# d'historique ("[N points ago]" au lieu de "[prev - N]") pour plus de clarte.
# Necessite un REENTRAINEMENT (l'ordre des embeddings change), jamais a activer sur
# un ckpt existant.
REORDER_VISUAL = os.environ.get("REORDER_VISUAL") == "1"
VIS_MARKER = "\x00VIS\x00"

# 23/10 : PROMPT_RALLY=1 ajoute "Serve: 1st|2nd" et "Rally: coup; coup; ..." au prompt du point
# courant (entre Server: et Winner:). Serve deduit du SEUL score (clip precedent du match au
# meme score -> 2nd). Rally = events GT au train (clip['events']), events PREDITS au test
# (meta_prompt['rally_pred'], ecrit par eval_tennis.predict_winners_from_spot). Les deux passent
# par render_rally(). Necessite un REENTRAINEMENT (prompt different), jamais sur un ckpt existant.
PROMPT_RALLY = os.environ.get("PROMPT_RALLY") == "1"

_RALLY_DIR = {"CC": "cross-court", "DL": "down the line", "DM": "down the middle",
              "II": "inside-in", "IO": "inside-out", "W": "wide", "B": "body", "T": "T"}
_RALLY_HAND = {"fh": "forehand", "bh": "backhand"}
_RALLY_RES = {"in": "in", "winner": "winner", "forced-err": "forced error",
              "unforced-err": "unforced error"}
_RALLY_VOCAB = None


def _rally_vocab():
    global _RALLY_VOCAB
    if _RALLY_VOCAB is None:
        import json
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "elements.json")) as f:
            tok2idx = json.load(f)
        _RALLY_VOCAB = (tok2idx, {v: k for k, v in tok2idx.items()})
    return _RALLY_VOCAB


def gt_events_as_index_sets(clip):
    """23/10 : events GT du clip (ordre temporel) -> liste de frozensets d'indices vocab
    (meme format que decode_pred_events / update_stats_from_events)."""
    tok2idx, _ = _rally_vocab()
    evs = sorted(clip.get("events") or [], key=lambda e: e.get("frame", 0))
    return [frozenset(tok2idx[t] for t in e["label"].split("_") if t in tok2idx) for e in evs]


def render_rally(events, near_name, far_name):
    """23/10 : liste de sets d'indices vocab (un par event, ordre temporel) -> 'a; b; c'.
    Chemin UNIQUE pour GT (train) et predit (test)."""
    _, idx2tok = _rally_vocab()
    shots = []
    for attrs in events:
        toks = {idx2tok[i] for i in attrs if i in idx2tok}
        parts = []
        if "near" in toks and near_name:
            parts.append(near_name)
        elif "far" in toks and far_name:
            parts.append(far_name)
        for h in ("fh", "bh"):
            if h in toks:
                parts.append(_RALLY_HAND[h])
        for t in ("slice", "drop", "lob", "volley", "smash", "approach"):
            if t in toks:
                parts.append(t)
        for t in ("serve", "return"):
            if t in toks:
                parts.append(t)
        if "serve" in toks:
            for c in ("deuce", "ad", "middle"):
                if c in toks:
                    parts.append(c)
        elif not any(t in toks for t in ("fh", "bh", "return")):
            parts.append("stroke")
        for d in ("CC", "DL", "DM", "IO", "II", "T", "B", "W"):
            if d in toks:
                parts.append(_RALLY_DIR[d])
        for r in ("in", "winner", "forced-err", "unforced-err"):
            if r in toks:
                parts.append(_RALLY_RES[r])
        if parts:
            shots.append(" ".join(parts))
    return "; ".join(shots)


def serve_nth(prev_clip, clip):
    """23/10 : '2nd' si le clip precedent du match a EXACTEMENT le meme score, sinon '1st'.
    Ne lit que meta_prompt sets/games/points (aucune GT d'events/winner)."""
    if prev_clip is not None:
        a, b = prev_clip.get("meta_prompt", {}) or {}, clip.get("meta_prompt", {}) or {}
        if a.get("points") == b.get("points") and a.get("games") == b.get("games") \
                and a.get("sets") == b.get("sets"):
            return "2nd"
    return "1st"


def annotate_serve_nth(clips):
    """23/10 : ecrit meta_prompt['serve_nth'] pour chaque clip (ordre de la liste = chronologique
    par match). Idempotent ; appele par le dataset (train ET test), meme fonction partout."""
    last = {}
    for c in clips:
        mp = c.get("meta_prompt")
        mid = match_id(c)
        if mp is not None:
            mp["serve_nth"] = serve_nth(last.get(mid), c)
        last[mid] = c

def clean_caption(cap):
    if not cap: return ""
    cap = cap.replace("<video>", "").strip()
    for marker in ("\n\nMetadata:", "\nMetadata:", "Metadata:"):
        idx = cap.find(marker)
        if idx != -1:
            cap = cap[:idx]
            break
    return cap.strip()

def match_id(clip):
    """Extracts the unique match identifier from a clip's video name to group history."""
    vid = clip.get("video", "")
    return vid.rsplit("_", 2)[0] if "_" in vid else vid

def build_memory_index(clips):
    """Maps each clip index to the list of previous clips from the SAME match."""
    groups = {}
    for i, c in enumerate(clips):
        groups.setdefault(match_id(c), []).append(i)
    
    mem_index = {}
    for indices in groups.values():
        for pos, idx in enumerate(indices):
            mem_index[idx] = [clips[prev_idx] for prev_idx in indices[:pos]]
    return mem_index

def build_long_term_stats_text(clip):
    """Mémoire LONG-TERME façon TennisExpert (L_t = {Ω_t(P1), Ω_t(P2)}, section
    4.3 du papier) : résumé textuel COMPRESSÉ des stats cumulées du match
    jusqu'à ce point, "service (aces, double faults, first-serve %), return
    (return points won), and overall point statistics", mis à jour de façon
    déterministe (pas de vidéo/événements bruts ici, juste du symbolique,
    contrairement à S_t). Source : clip['live_stats'], déjà présent dans nos
    données mais jamais branché au prompt jusqu'au 1er octobre. "" si absent."""
    stats = clip.get("live_stats")
    if not stats:
        return ""
    parts = []
    for player, s in stats.items():
        parts.append(
            f"{player} (Aces {s.get('Aces', 0)}, DF {s.get('Double Faults', 0)}, "
            f"1stSrv {s.get('1st Serve In %', '-')}, "
            f"1stRtWon {s.get('1st Srv Return Won', '-')}, "
            f"2ndRtWon {s.get('2nd Srv Return Won', '-')}, "
            f"Winners {s.get('Winners', 0)}, UE {s.get('Unforced Errors', 0)}, "
            f"PtsWon {s.get('Total Points Won', 0)})"
        )
    return "Match stats so far - " + " | ".join(parts) + "."


def _build_core_prompt(clip):
    """Constructs the base prompt from the pre-computed 'meta_prompt' dictionary."""
    mp = clip.get("meta_prompt", {})
    if not mp:
        return "professionally commentate this tennis point."

    prompt = (
        f"professionally commentate this tennis point. "
        f"Match: {mp.get('tournament', 'Tournament')} - {mp.get('round', 'Match')}, {mp.get('surface', 'Hard')} court. "
        f"Players: {mp.get('p1_name', 'Player 1')} ({mp.get('p1_hand', 'RH')}) vs {mp.get('p2_name', 'Player 2')} ({mp.get('p2_hand', 'RH')}). "
        f"Server: {mp.get('server', 'Player 1')}. "
    )

    if PROMPT_RALLY:
        # 23/10 : test -> rally_pred (spotting) ; train -> events GT. Meme rendu.
        if mp.get("serve_nth"):
            prompt += f"Serve: {mp['serve_nth']}. "
        rp = mp.get("rally_pred")
        evs = [frozenset(a) for a in rp] if rp is not None else gt_events_as_index_sets(clip)
        rally = render_rally(evs, clip.get("near_name"), clip.get("far_name"))
        if rally:
            prompt += f"Rally: {rally}. "

    if mp.get("winner"):
        prompt += f"Winner: {mp.get('winner')}. "
    if mp.get("situation"):
        prompt += f"Situation: {mp.get('situation')}. "

    prompt += f"Score - Sets: {mp.get('sets', {})} | Games: {mp.get('games', {})} | Points: {mp.get('points', {})}."
    return prompt

def build_long_term_stats_text_from_counts(player_stats, predicted=False):
    """Formate un dict de compteurs déjà agrégés (cf.
    group_heads.update_stats_from_events) en texte L_t, UTILISÉ À L'IDENTIQUE
    pour le train (compteurs depuis les événements GT de l'historique du match)
    et le test dynamique (compteurs depuis les événements PRÉDITS) : même
    fonction, même format textuel des deux côtés (1er octobre, avant ça,
    train utilisait clip['live_stats'] (8 champs, dont 1stSrv%/RtWon non
    dérivables des prédictions) et le test dynamique un format réduit
    incompatible à 4 champs, divergence corrigée ici).

    1stSrv%/DF/split retour 1er-2nd service (29/10) : réintégrés via le
    paramètre serve_num de update_stats_from_events (désormais toujours fourni
    par les deux appelants, prédit en test, dérivé déterministe des mêmes
    motifs d'événements GT en train), donc dérivables SANS divergence
    train/test cette fois, cf. sa docstring pour le détail de la dérivation.
    first_serve_attempts==0 -> "-" (pas de service observe dans l'historique).

    6 champs (04/11, aligne sur la description du papier, aces, double faults,
    first-serve %, return points won, winners, unforced errors (RIEN DE PLUS)) :
    retire 1stRtWon/2ndRtWon (split 1er/2nd service, hors spec) au profit du seul
    RetPtsWon combine, et retire PtsWon (overall points won, hors spec)."""
    if not player_stats:
        return ""
    parts = []
    for player, s in player_stats.items():
        fsa = s.get("first_serve_attempts", 0)
        fsrv_pct = f"{100.0 * s.get('first_serve_in', 0) / fsa:.0f}" if fsa else "-"
        parts.append(
            f"{player} (Aces {s.get('aces', 0)}, DF {s.get('double_faults', 0)}, "
            f"1stSrv% {fsrv_pct}, RetPtsWon {s.get('return_points_won', 0)}, "
            f"Winners {s.get('winners', 0)}, UE {s.get('unforced_errors', 0)})"
        )
    tag = " (prédites)" if predicted else ""
    return f"Match stats so far{tag} - " + " | ".join(parts) + "."


# SpotCap_GT (14/10), modes de prompt :
#   prompt_minimal                 : "professionally commentate this tennis point."
#   prompt_meta  ("classic")       : metadonnees du point seulement (match, joueurs, serveur, Winner, score), SANS stats
#   prompt_meta_memory ("mem4")    : les `memory_turns` points precedents (score + legende) + metadonnees du point, SANS stats
#   prompt_meta_memory_short_long  : stats cumulees du match (L_t) + points precedents (S_t) + metadonnees du point
# En test, `Winner:` doit etre PREDIT depuis le spotting (scripts/eval/eval_predicted_winner.py), jamais lu de la GT.
MEMORY_MODES = ("short_memory", "prompt_meta_memory", "prompt_meta_memory_short_long")
STATS_MODES = ("prompt_meta_memory_short_long",)


def build_prefix(clip, k, text_mode, meta_fields, mem_index=None, memory_turns=0,
                 stats_text=None, pred_cache=None, pred_ratio=0.0, rng=None):
    """pred_cache/pred_ratio (7 oct, scheduled sampling) : pour chaque tour passe
    de S_t, utilise la caption GENEREE (pred_cache[video]) au lieu de la GT avec
    probabilite pred_ratio (sinon GT, comportement inchange). pred_cache=None ou
    pred_ratio=0.0 -> GT partout, comme avant. `rng` : random.Random pour tirage
    reproductible (sinon module random)."""
    """Returns the final prefix to feed to the model.
    stats_text (1er octobre) : L_t déjà formaté, à fournir par l'appelant,
    cf. TennisFeatureCaptionDataset._gt_longterm_stats_text(), qui l'agrège
    depuis les événements GT de tout l'historique du match via
    group_heads.update_stats_from_events, EXACTEMENT comme le fait
    eval_dynmem_sequential.py côté prédictions, garantit le même format des
    deux côtés. None -> fallback sur clip['live_stats'] (ancien comportement,
    utilisé quand aucune mémoire n'est active/pas d'historique de match)."""
    if text_mode == "prompt_minimal":
        return "professionally commentate this tennis point."

    core_prompt = _build_core_prompt(clip)
    # L_t (TennisExpert) : stats cumulées du match, placées EN TÊTE du prefix
    # (avant S_t/[prev-N] et avant le point courant), contexte persistant du
    # match, lu en premier, indépendamment de la mémoire court-terme.
    if text_mode not in STATS_MODES:
        stats_text = ""                      # stats cumulees seulement en mode *_short_long
    elif stats_text is None:
        stats_text = build_long_term_stats_text(clip)
    stats_block = (stats_text + "\n\n") if stats_text else ""

    if text_mode in MEMORY_MODES and memory_turns > 0 and mem_index is not None:
        history_clips = mem_index.get(k, [])[-memory_turns:]
        hist_strs = []

        _rng = rng if rng is not None else random
        for i, hist_clip in enumerate(history_clips):
            cap = clean_caption(hist_clip.get("caption", ""))
            if pred_cache and pred_ratio > 0.0 and _rng.random() < pred_ratio:
                cached = pred_cache.get(hist_clip.get("video"))
                if cached:
                    cap = clean_caption(cached)
            if cap:
                dist = len(history_clips) - i

                h_mp = hist_clip.get("meta_prompt", {})
                score_str = f"Sets: {h_mp.get('sets', {})} | Games: {h_mp.get('games', {})} | Points: {h_mp.get('points', {})}"
                if HIST_WINNER_SERVER:
                    score_str += f" | Winner: {h_mp.get('winner', '')} | Server: {h_mp.get('server', '')}"
                tag = f"[{dist} points ago]" if REORDER_VISUAL else f"[prev - {dist}]"
                hist_strs.append(f"{tag} (Score - {score_str})\n{cap}")

        if hist_strs:
            hist_text = stats_block + "\n\n".join(hist_strs)
            if REORDER_VISUAL:
                return hist_text + "\n\n" + VIS_MARKER + "\n\n[current point]\n" + core_prompt
            return hist_text + "\n\n" + core_prompt

    # Fallback pour le mode "prompt_meta" classique sans historique
    return stats_block + core_prompt

def build_memory_video_segments(clip, k, mem_index, memory_turns):
    """Mémoire LONGUE façon TennisExpert (S_t = {(V_i, M_i, C_i)}) : renvoie,
    pour chacun des jusqu'à `memory_turns` points précédents du même match, un
    descripteur {"video": nom_du_clip_historique, "text": score+légende à
    placer APRÈS ses frames}. Contrairement à build_prefix (texte seul), on
    rattache ici les VRAIES frames de chaque point passé, text_modes.py reste
    sans accès au cache de features, c'est au dataset de résoudre "video" en
    tenseur (cf. TennisFeatureCaptionDataset._get_mem_segments)."""
    if mem_index is None or memory_turns <= 0:
        return []
    history_clips = mem_index.get(k, [])[-memory_turns:]
    segs = []
    for hist_clip in history_clips:
        cap = clean_caption(hist_clip.get("caption", ""))
        if not cap:
            continue
        h_mp = hist_clip.get("meta_prompt", {})
        score_str = (f"Sets: {h_mp.get('sets', {})} | Games: {h_mp.get('games', {})} "
                    f"| Points: {h_mp.get('points', {})}")
        segs.append({
            "video": hist_clip["video"],
            "text": f"(Score - {score_str})\n{cap}\n",
        })
    return segs


def build_prefix_dynmem(clip, text_mode, meta_fields, memory_caps, memory_turns=0,
                        predicted_stats_text=None):
    """Used at inference time when past captions are generated dynamically by the model.
    memory_caps : liste de tours passés, chacun soit
        {"caption": <texte généré>, "meta_prompt": <meta_prompt du point passé>} (score inclus,
        format aligné sur build_prefix (29/09), avant ça le score du passé était silencieusement
        perdu à l'inférence dynamique alors que l'entraînement le donnait toujours),
        soit une simple str (rétrocompat : caption seule, sans score, si l'appelant n'a pas encore
        le meta_prompt du point passé sous la main).
    predicted_stats_text (1er octobre) : L_t agrégé depuis les PRÉDICTIONS de spotting des
    points précédents (pas depuis clip['live_stats'], vérité terrain), à fournir par
    l'appelant (cf. eval_dynmem_sequential.py), text_modes.py reste sans état. None/"" ->
    pas de bloc stats (comportement précédent inchangé)."""
    if text_mode == "prompt_minimal":
        return "professionally commentate this tennis point."

    core_prompt = _build_core_prompt(clip)
    if text_mode not in STATS_MODES:
        predicted_stats_text = ""            # stats cumulees seulement en mode *_short_long
    stats_block = (predicted_stats_text + "\n\n") if predicted_stats_text else ""

    if text_mode in MEMORY_MODES and memory_turns > 0 and memory_caps:
        recent_caps = memory_caps[-memory_turns:]
        hist_strs = []

        for i, turn in enumerate(recent_caps):
            raw_cap = turn.get("caption", "") if isinstance(turn, dict) else turn
            h_mp = turn.get("meta_prompt", {}) if isinstance(turn, dict) else {}
            cleaned = clean_caption(raw_cap)
            if cleaned:
                dist = len(recent_caps) - i
                score_str = (f"Sets: {h_mp.get('sets', {})} | Games: {h_mp.get('games', {})} "
                             f"| Points: {h_mp.get('points', {})}")
                if HIST_WINNER_SERVER:
                    score_str += f" | Winner: {h_mp.get('winner', '')} | Server: {h_mp.get('server', '')}"
                tag = f"[{dist} points ago]" if REORDER_VISUAL else f"[prev - {dist}]"
                hist_strs.append(f"{tag} (Score - {score_str})\n{cleaned}")

        if hist_strs:
            hist_text = stats_block + "\n\n".join(hist_strs)
            if REORDER_VISUAL:
                return hist_text + "\n\n" + VIS_MARKER + "\n\n[current point]\n" + core_prompt
            return hist_text + "\n\n" + core_prompt

    return stats_block + core_prompt