"""
window_qa.py  (SpotCap_GT, 14/10)
=================================
Q&A déterministes générées pour une FENÊTRE vidéo [lo, hi] (frames originales) à partir des `events`
GT du clip, SANS contexte (pas de noms de joueurs, pas de score) et SANS numéro de frame : les
questions portent sur le CONTENU visible de la fenêtre, nombre de coups, présence d'un service,
fin de l'échange (winner / forced error / unforced error, qui gagne le point), description du
premier / dernier coup, présence d'une volée / d'un slice / d'un amorti / d'un lob / d'un smash /
d'une montée au filet / d'un revers / d'un coup droit, coups par joueur (near / far), séquence des coups.

Les joueurs sont désignés par leur côté caméra : "the near player" / "the far player".
"""
import random

from spotcap.qa_from_spot import parse_event, DIR_NAMES, HAND_NAMES

SIDE_TXT = {"near": "the near player", "far": "the far player"}
RESULT_TXT = {"winner": "a winner", "forced-err": "a forced error", "unforced-err": "an unforced error"}
ORD = ["first", "second", "third", "fourth", "fifth", "sixth"]
# présence : (question, test sur l'événement parsé)
PRESENCE = [
    ("Is there a volley in this clip?", lambda e: "volley" in e["flags"]),
    ("Is there a smash in this clip?", lambda e: "smash" in e["flags"]),
    ("Is there a slice in this clip?", lambda e: e["tech"] == "slice"),
    ("Is there a drop shot in this clip?", lambda e: e["tech"] == "drop"),
    ("Is there a lob in this clip?", lambda e: e["tech"] == "lob"),
    ("Does a player come to the net in this clip?", lambda e: "approach" in e["flags"]),
    ("Is there a backhand in this clip?", lambda e: e["hand"] == "bh"),
    ("Is there a forehand in this clip?", lambda e: e["hand"] == "fh"),
    ("Is there a return in this clip?", lambda e: e["type"] == "return"),
]


def _events(clip, lo, hi):
    out = []
    for ev in clip.get("events", []):
        f = int(ev["frame"])
        if lo <= f <= hi:
            out.append((f - lo, parse_event(ev["label"])))
    out.sort(key=lambda x: x[0])
    return [e for _, e in out]


def shot_phrase(e):
    """'a serve down the T' / 'a backhand slice cross-court' / 'a forehand volley down the line' (sans joueur, sans issue)"""
    if e["type"] == "serve":
        s = "a serve"
        if e["dir"]:
            s += f" {DIR_NAMES[e['dir']]}"
        return s
    parts = []
    if e["hand"]:
        parts.append(HAND_NAMES[e["hand"]])
    if e["tech"]:
        parts.append({"slice": "slice", "drop": "drop shot", "lob": "lob"}[e["tech"]])
    if "volley" in e["flags"]:
        parts.append("volley")
    elif "smash" in e["flags"]:
        parts.append("smash")
    if e["type"] == "return":
        parts.append("return")
    elif not parts:
        parts.append("ground stroke")
    s = " ".join(parts)
    s = ("an " if s[0] in "aeiou" else "a ") + s
    if e["dir"]:
        s += f" {DIR_NAMES[e['dir']]}"
    if "approach" in e["flags"]:
        s += " coming to the net"
    return s


def shot_sentence(e):
    """'The near player hits a backhand slice cross-court that stays in play.' / '..., a winner.'"""
    who = SIDE_TXT.get(e["side"], "A player")
    s = f"{who[0].upper() + who[1:]} hits {shot_phrase(e)}"
    if e["result"] in RESULT_TXT:
        s += f", {RESULT_TXT[e['result']]}"
    elif e["result"] == "in":
        s += " that stays in play"
    return s + "."


def _count_phrase(n):
    if n == 0:
        return "There are no shots in this clip."
    return "There is 1 shot." if n == 1 else f"There are {n} shots."


def generate_window_qa(clip, lo, hi, rng=random):
    """{catégorie: [(q, a), ...]} applicable à cette fenêtre."""
    evs = _events(clip, lo, hi)
    n = len(evs)
    cats = {}

    cats["count"] = [("How many shots are hit in this clip?", _count_phrase(n))]

    serves = [e for e in evs if e["type"] == "serve"]
    serve_q = [("Is there a serve in this clip?", "Yes." if serves else "No.")]
    if serves:
        serve_q.append(("Which player serves in this clip?", f"{SIDE_TXT[serves[0]['side']][0].upper() + SIDE_TXT[serves[0]['side']][1:]} serves."
                        if serves[0]["side"] else "The serving player is not identified."))
        serve_q.append(("Is the first shot of this clip a serve?", "Yes." if evs[0]["type"] == "serve" else "No."))
        # (31/10) reponse courte near/far (pas "The near player serves.") : utile pour forcer
        # le modele a produire un token de cote isole, complementaire de la question ci-dessus.
        if serves[0]["side"] in ("near", "far"):
            serve_q.append(("What side is the server on, near or far?",
                            "Near." if serves[0]["side"] == "near" else "Far."))
    cats["serve"] = serve_q

    if n:
        last = evs[-1]
        end_q = []
        if last["result"] in RESULT_TXT and last["side"]:
            who, other = SIDE_TXT[last["side"]], SIDE_TXT["far" if last["side"] == "near" else "near"]
            end_q.append(("How does the rally end in this clip?", f"It ends with {RESULT_TXT[last['result']]} by {who}."))
            end_q.append(("Does the rally end with a winner, a forced error or an unforced error?",
                          f"{RESULT_TXT[last['result']][0].upper() + RESULT_TXT[last['result']][1:]}."))
            winner = who if last["result"] == "winner" else other
            end_q.append(("Who wins the point?", f"{winner[0].upper() + winner[1:]} wins the point."))
        else:
            end_q.append(("How does the rally end in this clip?", "The rally does not end in this clip."))
            end_q.append(("Does the rally end with a winner, a forced error or an unforced error?", "The rally does not end in this clip."))
        cats["end"] = end_q

        desc = [("Describe the first shot of this clip.", shot_sentence(evs[0]))]
        if n >= 2:
            desc.append(("Describe the last shot of this clip.", shot_sentence(evs[-1])))
        if n >= 3:
            k = rng.randrange(1, min(n - 1, len(ORD)))
            desc.append((f"Describe the {ORD[k]} shot of this clip.", shot_sentence(evs[k])))
        cats["describe"] = desc

        side_n = {s: sum(1 for e in evs if e["side"] == s) for s in ("near", "far")}
        cats["player_count"] = [(f"How many shots does {SIDE_TXT[s]} hit in this clip?",
                                 f"{SIDE_TXT[s][0].upper() + SIDE_TXT[s][1:]} hits {'1 shot' if c == 1 else f'{c} shots'}.")
                                for s, c in side_n.items()]

        if n <= 6:
            items = [shot_phrase(e) for e in evs]
            cats["sequence"] = [("List the shots of this clip in order.", "; ".join(items) + ".")]

    # présence : positifs toujours proposés, négatifs sous-échantillonnés (2 max) pour ne pas noyer les "Yes"
    pos, neg = [], []
    for q, test in PRESENCE:
        (pos if any(test(e) for e in evs) else neg).append((q, "Yes." if any(test(e) for e in evs) else "No."))
    rng.shuffle(neg)
    cats["presence"] = pos + neg[:2]
    return cats


def sample_window_qa(clip, lo, hi, rng=random, cat_filter=None, cat_weights=None):
    """Une paire (q, a) : catégorie tirée parmi celles applicables (uniforme par défaut), puis une
    question de cette catégorie.
    cat_filter (25/10, focus fin de point) : None (défaut, inchangé) -> toutes les catégories ;
    sinon iterable de noms de catégories (cf. clés de generate_window_qa : count/serve/end/
    describe/player_count/sequence/presence) -> ne tire que parmi celles-ci (si aucune n'est
    applicable sur cette fenêtre, retombe sur None comme avant, pas de biais de fenêtre).
    cat_weights (31/10) : None (défaut) -> tirage uniforme comme avant ; sinon dict {categorie:
    poids} (categories absentes du dict -> poids 1) -> tirage pondéré (rng.choices) parmi les
    catégories APPLICABLES sur cette fenêtre, une catégorie boostée mais non applicable ici
    (ex. "end" sur une fenêtre sans fin de point) n'a toujours aucune chance d'être tirée."""
    cats = generate_window_qa(clip, lo, hi, rng)
    if cat_filter is not None:
        cats = {k: v for k, v in cats.items() if k in cat_filter}
    if not cats:
        return None
    names = sorted(cats)
    if cat_weights:
        weights = [cat_weights.get(k, 1.0) for k in names]
        cat = rng.choices(names, weights=weights, k=1)[0]
    else:
        cat = rng.choice(names)
    return rng.choice(cats[cat])
