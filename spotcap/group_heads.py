import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE   = [20, 13]
COURT  = [11, 8, 19]
TYPE   = [22, 21, 25]
DIR    = [1, 2, 3, 4, 5, 7, 0, 6]
RESULT = [17, 28, 15, 26]
HAND   = [14, 10]
TECH   = [23, 12, 18]

EXCL_GROUPS = {"side": SIDE, "court": COURT, "type": TYPE, "dir": DIR, "result": RESULT}
FLAGS = {"gs": 16, "approach": 9, "smash": 24, "volley": 27}
SERVE_IDX = 22

_ALL = SIDE + COURT + TYPE + DIR + RESULT + HAND + TECH + list(FLAGS.values())

NEAR_IDX, FAR_IDX = SIDE[0], SIDE[1]
WINNER_IDX, UNFORCED_IDX = RESULT[1], RESULT[3]


def update_stats_from_events(player_stats, events, near_name, far_name, serve_num=None):
    """L_t (TennisExpert) agrégé depuis une liste d'ÉVÉNEMENTS D'UN POINT (frozensets
    d'indices vocab globaux (même format que gt_events_kept()/decode_pred_events(),
    GT ou PRÉDITS indifféremment), 1er octobre, unifie train (GT) et test dynamique
    (prédit) sur EXACTEMENT la même fonction, donc le même format textuel).
    player_stats : dict mutable {name: {aces,winners,unforced_errors,return_points_won,
    points_won,double_faults,first_serve_attempts,first_serve_in,return_points_won_1st,
    return_points_won_2nd}}, modifié en place.

    Dérivations :
      - winners/unforced_errors : RESULT sur l'événement, attribué au côté qui l'a joué.
      - ace : serve + winner, côté serveur.
      - point gagné : côté du DERNIER événement si winner, sinon le côté opposé.
      - point gagné au retour : le gagnant n'est PAS le côté qui a servi (1er événement),
        splitté en return_points_won_1st/2nd selon serve_num.

    serve_num (porte de final_SpotCap 18/10, generalisee 29/10 a double_faults/1stSrv%/
    split retour) : numero du service par lequel commence le clip (meta_prompt['serve_num'],
    PREDIT par l'etat incremental de eval_tennis.predict_winners_from_spot en test ;
    derive de facon DETERMINISTE depuis les memes motifs d'evenements GT en train, cf.
    dataset_tennis_caption.py::_gt_longterm_stats_text, meme logique des deux cotes,
    seule la source des evenements change (GT vs predits), comme pour tout le reste de
    cette fonction). Sans lui (None, comportement legacy) l'heuristique "1 seul evenement
    serve+unforced-err" reste AMBIGUE (faute de 1er service, point continue au clip
    SUIVANT (~72-93% des cas mesures le 1er octobre), VS double faute, point conclu) :
      - serve_num == 1 : faute de 1er service -> first_serve_attempts++, point exclu de
        points_won/return_points_won (continue au clip suivant, score inchange).
      - serve_num == 2 : le meme motif est cette fois une DOUBLE FAUTE, non ambigu ->
        double_faults++, point_won/return_points_won(_2nd) attribues au relanceur.
      - tout AUTRE clip a serve_num == 1 (ace, ou rallye qui continue dans le MEME clip) :
        first_serve_in++ (le 1er service est passe, que le point se conclue ici ou pas).
    None (defaut) -> comportement d'origine strictement inchange (champs a 0, cas exclu)."""
    for name in (near_name, far_name):
        player_stats.setdefault(name, {"aces": 0, "winners": 0,
                                       "unforced_errors": 0, "return_points_won": 0,
                                       "points_won": 0, "double_faults": 0,
                                       "first_serve_attempts": 0, "first_serve_in": 0,
                                       "return_points_won_1st": 0, "return_points_won_2nd": 0})
    if not events:
        return

    def side_name(attrs):
        if NEAR_IDX in attrs:
            return near_name
        if FAR_IDX in attrs:
            return far_name
        return None

    for attrs in events:
        s = side_name(attrs)
        if s is None:
            continue
        if WINNER_IDX in attrs:
            player_stats[s]["winners"] += 1
            if SERVE_IDX in attrs:
                player_stats[s]["aces"] += 1
        elif UNFORCED_IDX in attrs:
            player_stats[s]["unforced_errors"] += 1

    server_side = side_name(events[0]) if SERVE_IDX in events[0] else None
    # single_fault_event : CE clip, pris isolement, est "1 seul coup = service faute",
    # ambigu sans serve_num (faute de 1er service, point continue au clip suivant, VS
    # double faute, point conclu), cf. docstring. Avec serve_num connu (18/10, PREDIT par
    # eval_tennis.predict_winners_from_spot en test, derive deterministe depuis les
    # evenements GT en train, meme logique des deux cotes), on peut enfin distinguer :
    #   serve_num == 1 -> faute de 1er service (1stSrv% derivable, point continue)
    #   serve_num == 2 -> double faute (DF comptee, point conclu au relanceur)
    single_fault_event = (len(events) == 1 and server_side is not None
                          and UNFORCED_IDX in events[0])
    if serve_num == 1 and server_side is not None:
        player_stats[server_side]["first_serve_attempts"] += 1
        if not single_fault_event:
            player_stats[server_side]["first_serve_in"] += 1
    if serve_num == 2 and single_fault_event:
        player_stats[server_side]["double_faults"] += 1
    ambiguous_single_fault = single_fault_event and serve_num != 2
    if ambiguous_single_fault:
        return  # point probablement pas conclu (continue au clip suivant), on ne compte pas

    last_side = side_name(events[-1])
    if last_side is not None:
        winner_name = last_side if WINNER_IDX in events[-1] else (
            far_name if last_side == near_name else near_name)
        player_stats[winner_name]["points_won"] += 1
        if server_side is not None and winner_name != server_side:
            player_stats[winner_name]["return_points_won"] += 1
            if serve_num == 2:
                player_stats[winner_name]["return_points_won_2nd"] += 1
            else:
                player_stats[winner_name]["return_points_won_1st"] += 1


# ---------------------------------------------------------------------------- #
# L_t deterministe depuis point_outcome (9 oct) : alternative a
# update_stats_from_events qui reconstruit L_t depuis les EVENEMENTS (GT au train,
# PREDITS par le spotting a l'eval, un accumulateur non borne qui derive avec les
# erreurs de spotting au fil du match, cf. diagnostic agent). Ici on reconstruit
# depuis clip["point_outcome"] (annotation texte "Player winner"/"Player
# unforced-error"/"Player forced-error", meme source que meta_prompt["winner"] du
# point courant deja donne au modele) + le score (meta_prompt) pour points_won/
# return_points_won (aucune dependance au spotting predit pour winners/UE/aces).
# ---------------------------------------------------------------------------- #

def map_player_name(label, near_name, far_name):
    """'SINNER' / 'Jannik Sinner' / 'Auger-Aliassime' -> near_name|far_name (None si
    inconnu). Matching tolerant (casse, tirets, points, nom de famille seul)."""
    if not label:
        return None
    l = label.lower().replace("-", " ").replace(".", "").split()
    for nm in (near_name, far_name):
        if not nm:
            continue
        n = nm.lower().replace("-", " ").replace(".", "").split()
        if not n:
            continue
        if all(t in n for t in l) or n[-1] == l[-1]:
            return nm
    return None


def _same_score(a, b):
    return (a.get("points") == b.get("points") and a.get("games") == b.get("games")
            and a.get("sets") == b.get("sets"))


_EMPTY_LT = lambda: {"aces": 0, "winners": 0, "unforced_errors": 0,
                      "return_points_won": 0, "points_won": 0}


def lt_meta_begin(player_stats, pending, clip):
    """A appeler AVANT de construire le prefix du clip courant : attribution
    DIFFEREE du point du clip precedent. pending = (winner_name, server_name,
    prev_meta_prompt) ou None. Le point n'est compte que si le score a bouge entre
    les deux clips (equivalent deterministe du garde-fou "single serve+UE ambigu"
    de update_stats_from_events) ; si le score n'a PAS bouge (point decoupe en
    plusieurs micro-clips, ex. 1er service + echange), le pending est REPORTE
    (pas jete) et sera consomme au prochain clip ou le score aura enfin bouge."""
    if pending is not None:
        pw, srv, prev_mp = pending
        if pw not in player_stats:
            return None
        if _same_score(prev_mp, clip.get("meta_prompt", {})):
            return pending
        player_stats[pw]["points_won"] += 1
        if srv and pw != srv:
            player_stats[pw]["return_points_won"] += 1
    return None


def lt_meta_end(player_stats, pending, clip, n_events):
    """A appeler APRES le clip courant (une fois ses evenements connus, GT ou
    predits, n_events sert uniquement a l'heuristique ace). Lit
    clip['point_outcome'] ('Player winner'/'Player unforced-error'/...), attribue
    winners/unforced_errors/aces (ace = winner du serveur avec <=1 evenement total
    sur le point). forced-error : rien compte (comme update_stats_from_events).
    pending (celui renvoye par lt_meta_begin pour ce MEME clip) est PRESERVE
    (pas ecrase par None) quand ce clip n'a pas de point_outcome exploitable,
    sinon un pending encore en attente (score pas bouge) serait perdu silencieusement.
    Renvoie le nouveau 'pending' (a consommer par le prochain lt_meta_begin)."""
    near, far = clip.get("near_name"), clip.get("far_name")
    for nm in (near, far):
        if nm:
            player_stats.setdefault(nm, _EMPTY_LT())
    o = clip.get("point_outcome")
    if not o:
        return pending
    parts = o.rsplit(" ", 1)
    if len(parts) != 2:
        return pending
    player, typ = parts
    pl = map_player_name(player, near, far)
    srv = map_player_name(clip.get("meta_prompt", {}).get("server"), near, far)
    if pl is None:
        return pending
    if typ == "winner":
        player_stats[pl]["winners"] += 1
        if pl == srv and n_events <= 1:
            player_stats[pl]["aces"] += 1
    elif typ == "unforced-error":
        player_stats[pl]["unforced_errors"] += 1
    pw = pl if typ == "winner" else (far if pl == near else near)
    return (pw, srv, clip.get("meta_prompt", {}))


# Optional per-axis class weights (inverse-frequency), produced by
# compute_class_weights.py. If class_weights.json is absent, training is uniform.
import os, json as _json
_CW_CACHE = {"loaded": False, "w": {}}

def _load_class_weights(device):
    if not _CW_CACHE["loaded"]:
        _CW_CACHE["loaded"] = True
        path = os.environ.get("CLASS_WEIGHTS", "class_weights.json")
        if os.path.exists(path):
            raw = _json.load(open(path))
            _CW_CACHE["w"] = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw.items()}
            print(f"[group_loss] per-axis class weights loaded from {path}: "
                  f"{sorted(_CW_CACHE['w'].keys())}")
        else:
            print("[group_loss] no class_weights.json -> uniform CE per axis")
    # move to device lazily
    return {k: v.to(device) for k, v in _CW_CACHE["w"].items()}


def validate_groups(n_classes):
    """Guard: the group index constants must PARTITION range(n_classes) exactly.
    If this fails, your vocab order differs from the one these constants assume."""
    assert len(_ALL) == n_classes == 29, (len(_ALL), n_classes)
    assert sorted(_ALL) == list(range(n_classes)), \
        f"group indices do not partition range({n_classes}); vocab order mismatch"


class GroupHeads(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.head_side   = nn.Linear(d_model, len(SIDE))
        self.head_court  = nn.Linear(d_model, len(COURT))
        self.head_type   = nn.Linear(d_model, len(TYPE))
        self.head_dir    = nn.Linear(d_model, len(DIR))
        self.head_result = nn.Linear(d_model, len(RESULT))
        self.head_hand   = nn.Linear(d_model, len(HAND))
        self.head_tech   = nn.Linear(d_model, len(TECH) + 1)
        self.head_flags  = nn.Linear(d_model, len(FLAGS))

    def forward(self, x):
        return {
            "side":   self.head_side(x),
            "court":  self.head_court(x),
            "type":   self.head_type(x),
            "dir":    self.head_dir(x),
            "result": self.head_result(x),
            "hand":   self.head_hand(x),
            "tech":   self.head_tech(x),
            "flags":  self.head_flags(x),
        }


def build_group_targets(fine_label):
    def idx_target(group):
        sub = fine_label[..., group]
        present = sub.sum(-1) > 0
        tgt = sub.argmax(-1)
        tgt = torch.where(present, tgt, torch.full_like(tgt, -100))
        return tgt

    tgt = {name: idx_target(g) for name, g in EXCL_GROUPS.items()}
    tgt["hand"] = idx_target(HAND)

    tech_sub = fine_label[..., TECH]
    has_tech = tech_sub.sum(-1) > 0
    tech_tgt = torch.where(has_tech, tech_sub.argmax(-1),
                           torch.full_like(tech_sub.argmax(-1), len(TECH)))
    tgt["tech"] = tech_tgt

    flag_idx = [FLAGS["gs"], FLAGS["approach"], FLAGS["smash"], FLAGS["volley"]]
    tgt["flags"] = fine_label[..., flag_idx]
    return tgt


def group_loss(logits, fine_label, event_mask, reduce="mean", axis_weights=None):
    """axis_weights (31/10) : None (defaut) -> inchange, chaque axe pese 1.0 dans la moyenne/somme.
    Sinon dict {axe: poids} (axes = side/court/type/dir/result/hand/tech/flags, axe absent du dict
    -> poids 1.0) -> chaque terme de CE (ou BCE pour flags) est multiplie par son poids AVANT la
    moyenne/somme sur n_terms (objectif : sur-ponderer des axes precis, ex. result/type/side,
    les plus directement lus par les questions window_qa "end"/"serve") sans toucher aux autres."""
    tgt = build_group_targets(fine_label)
    m = event_mask.reshape(-1) > 0
    if m.sum() == 0:
        return sum(v.reshape(-1, v.shape[-1]).sum() for v in logits.values()) * 0.0

    cw = _load_class_weights(logits["side"].device)   # {} if no json -> uniform
    aw = axis_weights or {}

    total = logits["side"].sum() * 0.0
    n_terms = 0
    for name in ["side", "court", "type", "dir", "result", "hand", "tech"]:
        lg = logits[name].reshape(-1, logits[name].shape[-1])[m]
        tg = tgt[name].reshape(-1)[m]
        valid = tg != -100
        if valid.any():
            w = cw.get(name, None)
            total = total + aw.get(name, 1.0) * F.cross_entropy(lg[valid], tg[valid], weight=w)
            n_terms += 1

    fl_lg = logits["flags"].reshape(-1, len(FLAGS))[m]
    fl_tg = tgt["flags"].reshape(-1, len(FLAGS))[m].float()
    if fl_lg.numel() > 0:
        total = total + aw.get("flags", 1.0) * F.binary_cross_entropy_with_logits(fl_lg, fl_tg)
        n_terms += 1

    # reduce="mean" (historique, défaut) : garde la group loss à l'échelle d'une
    # seule CE (~0.5), comparable à coarse/cap, pour que le spot n'écrase pas le
    # captioning, mais dilue le signal de spot par ~8 (n_terms) par rapport au
    # spotter Mamba (train_frames_nommfuser_attn.py) qui SOMME ses 8 sous-pertes.
    # reduce="sum" (28/09, pré-entraînement e2e) : même magnitude que le spotter
    # Mamba (à lam_group=spot_weight=1.0 égal), teste si ce goulot expliquait le
    # plafond ~62-63 des approches LLM.
    if reduce == "sum":
        return total
    return total / max(1, n_terms)


@torch.no_grad()
def decode_group_logits(logits_at_p):
    pick = set()
    pick.add(SIDE[int(logits_at_p["side"].argmax())])
    pick.add(COURT[int(logits_at_p["court"].argmax())])
    t = TYPE[int(logits_at_p["type"].argmax())]
    pick.add(t)
    pick.add(DIR[int(logits_at_p["dir"].argmax())])
    pick.add(RESULT[int(logits_at_p["result"].argmax())])
    if t != SERVE_IDX:
        pick.add(HAND[int(logits_at_p["hand"].argmax())])
    tech_choice = int(logits_at_p["tech"].argmax())
    if tech_choice < len(TECH):
        pick.add(TECH[tech_choice])
    flag_idx = [FLAGS["gs"], FLAGS["approach"], FLAGS["smash"], FLAGS["volley"]]
    probs = torch.sigmoid(logits_at_p["flags"])
    for j, vi in enumerate(flag_idx):
        if probs[j] > 0.5:
            pick.add(vi)
    return frozenset(pick)