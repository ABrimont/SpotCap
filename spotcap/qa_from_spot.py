"""
qa_from_spot.py
================
Génère des paires (question, réponse) déterministes à partir des `events`
GT d'un clip F3Set (conception complète dans `SpotCap/question.md`,
14/09). Connecte spotting <-> caption sur F3Set (qui n'a PAS de vraies
captions humaines) : ces QA remplacent le rôle de "caption" pour les
clips F3Set dans `train_curriculum.py`, au lieu de laisser F3Set
n'entraîner que la tête de spotting brute (`cap_on=False`, écart trouvé
et documenté le 16/09).

Adapté au schéma RÉEL de `f3set-tennis/{train,test}.json` (vérifié
16/09) : contrairement à ce que `question.md` supposait (hérité des
champs riches de TennisExpert), F3Set n'a PAS `meta_prompt`/
`live_stats`/`point_outcome`, seulement `events`, `near_name`/
`far_name`/`near_hand`/`far_hand`, `near_set`/`near_game`/`near_point`/
`far_...`. Categories réduites en conséquence :
  - Pas de questions "aces so far" / "% premier service" (indisponibles).
  - Pas de question de score par points (`near_point`/`far_point`) :
    état avant/après le point non vérifiable ici (même prudence que
    `question.md` sur `meta_prompt.points`) -> exclu.
  - Tournoi/round : parsés depuis le nom du fichier vidéo (format
    stable vérifié sur des dizaines d'exemples :
    "YYYYMMDD-Genre-Tournoi-Round-Joueur1_Joueur2_start_end").

Choix retenus parmi les points ouverts de `question.md` :
  - Réponses en phrases courtes mais complètes (pas des labels bruts).
  - Toutes les questions applicables générées par clip (le tirage d'UNE
    question par step d'entraînement se fait côté dataset (cf.
    `dataset_tennis_caption.py::qa_mode`) pour varier l'exposition
    epoch après epoch sans exploser la taille du texte par sample).
  - "Ace" / "1st serve" exclus (non dérivables directement de `events`).
"""
import random

SIDE_VALS = {"near", "far"}
COURT_VALS = {"deuce", "ad", "middle"}
TYPE_VALS = {"serve", "return", "stroke"}
HAND_VALS = {"fh", "bh"}
TECH_VALS = {"slice", "drop", "lob"}
DIR_VALS = {"CC", "DL", "DM", "II", "IO", "W", "B", "T"}
FLAG_VALS = {"gs", "approach", "smash", "volley"}
RESULT_VALS = {"in", "winner", "forced-err", "unforced-err"}

DIR_NAMES = {"CC": "cross-court", "DL": "down the line", "DM": "down the middle",
             "II": "inside-in", "IO": "inside-out", "W": "wide", "B": "at the body",
             "T": "down the T"}
COURT_NAMES = {"deuce": "deuce court", "ad": "ad court", "middle": "middle"}
HAND_NAMES = {"fh": "forehand", "bh": "backhand"}


def parse_event(label):
    toks = [t for t in label.split("_") if t and t != "-"]
    ev = {"side": None, "court": None, "type": None, "hand": None,
          "tech": None, "dir": None, "flags": [], "result": None}
    for t in toks:
        if t in SIDE_VALS: ev["side"] = t
        elif t in COURT_VALS: ev["court"] = t
        elif t in TYPE_VALS: ev["type"] = t
        elif t in HAND_VALS: ev["hand"] = t
        elif t in TECH_VALS: ev["tech"] = t
        elif t in DIR_VALS: ev["dir"] = t
        elif t in FLAG_VALS: ev["flags"].append(t)
        elif t in RESULT_VALS: ev["result"] = t
    return ev


def _name(clip, side):
    return clip.get("near_name") if side == "near" else clip.get("far_name")


def _other(side):
    return "far" if side == "near" else "near"


def _shot_desc(clip, ev, include_side=True):
    parts = []
    if include_side and ev["side"]:
        parts.append(_name(clip, ev["side"]) + "'s")
    if ev["hand"]:
        parts.append(HAND_NAMES[ev["hand"]])
    if ev["type"] == "serve":
        parts.append("serve")
    if ev["tech"]:
        parts.append(ev["tech"])
    desc = " ".join(parts) if parts else "shot"
    if ev["dir"]:
        desc += f" {DIR_NAMES[ev['dir']]}"
    if ev["result"] == "winner":
        desc += ", a winner"
    elif ev["result"] == "forced-err":
        desc += ", a forced error"
    elif ev["result"] == "unforced-err":
        desc += ", an unforced error"
    return desc


ROUND_NAMES = {"F": "Final", "SF": "Semifinal", "QF": "Quarterfinal",
               "R16": "Round of 16", "R32": "Round of 32", "R64": "Round of 64",
               "R128": "Round of 128", "RR": "Round Robin"}


def parse_video_meta(video):
    """'20220906-M-US_Open-QF-Casper_Ruud-Matteo_Berrettini_108415_108551'
    -> ('US Open', 'Quarterfinal'). Format vérifié stable sur f3set-tennis
    (16/09)."""
    parts = video.split("-")
    if len(parts) >= 4:
        return parts[2].replace("_", " "), ROUND_NAMES.get(parts[3], parts[3])
    return None, None


def generate_qa(clip):
    """clip : dict F3Set (events + near/far_name/...). Retourne la liste
    de TOUTES les paires (question, réponse) applicables, déterministe,
    aucun aléatoire ici (le tirage se fait en aval)."""
    raw_events = clip.get("events", [])
    if not raw_events:
        return []
    events = [parse_event(e["label"]) for e in raw_events]
    n = len(events)
    near, far = clip.get("near_name") or "the near player", clip.get("far_name") or "the far player"
    qa = []

    # ---- 1. comptage ---------------------------------------------------- #
    qa.append(("How many shots are there in this point?",
               f"There {'is' if n == 1 else 'are'} {n} shot{'s' if n != 1 else ''} in this point."))
    non_serve = sum(1 for e in events if e["type"] != "serve")
    qa.append(("How many groundstrokes were hit, excluding the serve?",
               f"{non_serve} groundstroke{'s' if non_serve != 1 else ''} "
               f"{'were' if non_serve != 1 else 'was'} hit, excluding the serve."))
    for side, name in (("near", near), ("far", far)):
        c = sum(1 for e in events if e["side"] == side)
        qa.append((f"How many shots did {name} hit?",
                   f"{name} hit {c} shot{'s' if c != 1 else ''}."))
        for hand in ("fh", "bh"):
            hc = sum(1 for e in events if e["side"] == side and e["hand"] == hand)
            if hc > 0:
                qa.append((f"How many {HAND_NAMES[hand]}s did {name} hit?",
                           f"{name} hit {hc} {HAND_NAMES[hand]}{'s' if hc != 1 else ''}."))
    dm = sum(1 for e in events if e["dir"] == "DM")
    if dm > 0:
        qa.append(("How many shots landed down the middle?",
                   f"{dm} shot{'s' if dm != 1 else ''} landed down the middle."))

    # ---- 2. qui gagne / qui perd ----------------------------------------- #
    last = events[-1]
    if last["result"] == "winner" and last["side"]:
        winner = last["side"]
        qa.append(("Who won this point?", f"{_name(clip, winner)} won the point with a winner."))
    elif last["result"] in ("forced-err", "unforced-err") and last["side"]:
        loser = last["side"]
        winner = _other(loser)
        kind, art = ("forced", "a") if last["result"] == "forced-err" else ("unforced", "an")
        qa.append(("Who won this point?",
                   f"{_name(clip, winner)} won the point after {_name(clip, loser)} "
                   f"made {art} {kind} error."))
        qa.append(("Who made the error that ended the point?",
                   f"{_name(clip, loser)} made the error."))

    # ---- 3. service ------------------------------------------------------- #
    # NB (18/09) : "Who is serving this point?" retirée, la réponse est un
    # des deux noms déjà donnés texto dans le contexte du prompt ("Players:
    # X vs Y."), donc devinable sans regarder la vidéo (confirmé : loss quasi
    # nulle observée en training sur cette catégorie précise). Les autres
    # questions "qui" (winner/erreur) nécessitent de savoir COMMENT le point
    # s'est terminé, pas juste de recopier un nom -> gardées.
    serve = events[0]
    if serve["type"] == "serve" and serve["side"]:
        if serve["court"]:
            qa.append(("Which court did the serve go to, deuce or ad?",
                       f"The serve went to the {COURT_NAMES[serve['court']]}."))
        if serve["dir"]:
            qa.append(("Where was the serve placed?",
                       f"The serve was placed {DIR_NAMES[serve['dir']]}."))
        if n > 1:
            ret = events[1]
            missed = (n == 2 and ret["result"] in ("forced-err", "unforced-err"))
            qa.append(("Did the return come back in play?",
                       "No, the return did not come back in play." if missed
                       else "Yes, the return came back in play."))

    # ---- 4. coup n°X ------------------------------------------------------ #
    ordinal = {1: "1st", 2: "2nd", 3: "3rd"}
    for i, ev in enumerate(events):
        k = i + 1
        ordk = ordinal.get(k, f"{k}th")
        qa.append((f"What is the {ordk} shot of the rally (counting the serve as the 1st shot)?",
                   f"The {ordk} shot is {_shot_desc(clip, ev)}."))
    if last["dir"]:
        qa.append(("In which direction was the last shot hit?",
                   f"The last shot was hit {DIR_NAMES[last['dir']]}."))
    qa.append(("What was the very first shot of the point?",
               f"The first shot was {_shot_desc(clip, events[0])}."))

    # ---- 5. faute / fin de point ------------------------------------------ #
    if last["result"]:
        if last["result"] == "winner":
            qa.append(("Did the point end in a winner or an error?", "It ended in a winner."))
        else:
            kind, art = ("forced error", "a") if last["result"] == "forced-err" else ("unforced error", "an")
            qa.append(("Did the point end in a winner or an error?", f"It ended in {art} {kind}."))
        qa.append(("What shot ended the point?",
                   f"The point ended with {_shot_desc(clip, last, include_side=False)}."))

    # ---- 6. techniques spéciales (flags) ----------------------------------- #
    all_flags = set(f for e in events for f in e["flags"])
    all_tech = set(e["tech"] for e in events if e["tech"])
    qa.append(("Was there a volley in this point?",
               "Yes, there was a volley." if "volley" in all_flags else "No, there was no volley."))
    qa.append(("Was a smash played?",
               "Yes, a smash was played." if "smash" in all_flags else "No, there was no smash."))
    if all_tech & {"drop", "lob"}:
        used = "/".join(t for t in ("drop", "lob") if t in all_tech)
        qa.append(("Was a drop shot or a lob used?", f"Yes, a {used} was used."))
    else:
        qa.append(("Was a drop shot or a lob used?", "No, neither a drop shot nor a lob was used."))
    qa.append(("Did either player approach the net?",
               "Yes, a player approached the net." if "approach" in all_flags
               else "No, neither player approached the net."))
    qa.append(("Was the point played entirely from the baseline?",
               "No, at least one player left the baseline."
               if all_flags & {"approach", "volley", "smash"}
               else "Yes, the point was played entirely from the baseline."))

    # ---- 7. tournoi / round (depuis le nom du fichier) --------------------- #
    tournament, round_ = parse_video_meta(clip.get("video", ""))
    if tournament and round_:
        qa.append(("What tournament and round is this?",
                   f"This is the {round_} of the {tournament}."))

    # ---- 8. oui/non anti-hallucination -------------------------------------- #
    for side, name in (("near", near), ("far", far)):
        has_bh_winner = any(e["side"] == side and e["hand"] == "bh" and e["result"] == "winner"
                            for e in events)
        qa.append((f"Did {name} hit a backhand winner?",
                   f"Yes, {name} hit a backhand winner." if has_bh_winner
                   else f"No, {name} did not hit a backhand winner."))
    qa.append(("Did the rally go past 4 shots?",
               "Yes, the rally went past 4 shots." if n > 4 else "No, the rally did not go past 4 shots."))
    for side, name in (("near", near), ("far", far)):
        came_net = any(e["side"] == side and (set(e["flags"]) & {"approach", "volley", "smash"})
                       for e in events)
        qa.append((f"Did {name} come to the net?",
                   f"Yes, {name} came to the net." if came_net else f"No, {name} did not come to the net."))

    return qa


def sample_one_qa(clip, rng=None):
    """Tire UNE paire (question, réponse) au hasard parmi celles applicables
    à ce clip. `rng` : random.Random optionnel (sinon utilise le module
    `random` global). Retourne None si le clip n'a pas d'events."""
    qa = generate_qa(clip)
    if not qa:
        return None
    picker = rng.choice if rng is not None else random.choice
    return picker(qa)
