#!/usr/bin/env python3
"""
f3set_metrics.py
================
Reproduction EXACTE des métriques Edit et F1evt (event-wise F1) telles que
calculées dans UMEG-Net (fonction `evaluate` de train_umeg-net.py) et F3Set.

Point d'entrée principal :
    compute_edit_and_f1evt(pred_seqs, gt_seqs, delta=1)

où `pred_seqs` et `gt_seqs` sont des listes (une entrée par vidéo) de séquences
d'entiers AU NIVEAU FRAME :
    - un entier par frame,
    - 0 = fond / pas d'événement,
    - un entier > 0 = un "type d'événement" (obtenu en encodant le vecteur
      multi-hot fine en binaire, cf. multihot_to_int).

Les deux séquences d'une même vidéo doivent avoir la MÊME longueur (alignées frame à frame).

Rien d'autre n'est nécessaire pour réutiliser ces métriques partout : il suffit de
produire ces séquences d'entiers, exactement comme UMEG-Net le fait en interne.
"""

from itertools import groupby
import numpy as np


# ---------------------------------------------------------------------------
# 1) Edit score (Levenshtein normalisée), identique à util/eval.py de F3Set
# ---------------------------------------------------------------------------
def _levenstein(p, y, norm=False):
    """Distance de Levenshtein entre deux séquences de tokens (ici des entiers)."""
    m_row = len(p)
    n_col = len(y)
    D = np.zeros([m_row + 1, n_col + 1], dtype=np.float64)
    for i in range(m_row + 1):
        D[i, 0] = i
    for j in range(n_col + 1):
        D[0, j] = j
    for j in range(1, n_col + 1):
        for i in range(1, m_row + 1):
            if y[j - 1] == p[i - 1]:
                D[i, j] = D[i - 1, j - 1]
            else:
                D[i, j] = min(D[i - 1, j] + 1,
                              D[i, j - 1] + 1,
                              D[i - 1, j - 1] + 1)
    if norm:
        denom = max(m_row, n_col)
        # Garde-fou : cas des deux séquences vides (vidéo sans événement).
        # F3Set d'origine ne le gère pas (division par 0) ; deux séquences
        # vides sont identiques -> 100.  N'affecte aucun cas avec événements.
        if denom == 0:
            return 100.0
        score = (1 - D[-1, -1] / denom) * 100
    else:
        score = D[-1, -1]
    return score


def edit_score(recognized, ground_truth, norm=True):
    """Edit score entre deux séquences DÉJÀ collapsées (sans les 0).

    C'est l'appel exact de UMEG-Net : `edit_score(pred, gt)` avec norm=True,
    renvoyant un pourcentage (0-100).
    """
    return _levenstein(recognized, ground_truth, norm)


# ---------------------------------------------------------------------------
# 2) Métrique combinée Edit + F1evt sur séquences frame-level d'entiers
# ---------------------------------------------------------------------------
def compute_edit_and_f1evt(pred_seqs, gt_seqs, delta=1, return_per_video=False):
    """
    Reproduit exactement le bloc métrique de UMEG-Net `evaluate()`.

    Args:
        pred_seqs : liste de séquences frame-level (entiers), une par vidéo.
                    0 = fond, >0 = événement. `preds` déjà "gatées" par le coarse
                    (cf. decode_f3set_tennis / apply_coarse_gating).
        gt_seqs   : idem pour la vérité terrain (labels).
        delta     : demi-fenêtre de tolérance temporelle pour le matching
                    événementiel. UMEG-Net utilise delta=1 pour f3set-tennis.
                    (Attention : ce n'est PAS la tolérance style-mAP 2/4.)
        return_per_video : si True, renvoie aussi la liste des edit scores par vidéo.

    Returns:
        dict {'edit': float (0-100), 'f1_evt': float (0-1)}
        (+ 'edit_per_video': list si return_per_video)
    """
    assert len(pred_seqs) == len(gt_seqs), "pred_seqs et gt_seqs doivent avoir la même longueur"

    edit_scores = []
    # f1_event : clé = entier d'événement, valeur = [tp, fp, fn]
    f1_event = {}

    for preds, labels in zip(pred_seqs, gt_seqs):
        preds = list(preds)
        labels = list(labels)
        n = len(preds)
        assert len(labels) == n, "Chaque paire (pred, gt) doit être alignée frame à frame"

        # ---- F1 événementiel (matching dans une fenêtre ±delta) ----
        for i in range(n):
            lo = max(0, i - delta)
            hi = min(n, i + delta + 1)

            # True positive : événement prédit retrouvé dans les labels voisins
            if preds[i] > 0 and preds[i] in labels[lo:hi]:
                f1_event.setdefault(preds[i], [0, 0, 0])[0] += 1

            # False positive : prédiction alors qu'aucun label voisin
            if preds[i] > 0 and sum(labels[lo:hi]) == 0:
                f1_event.setdefault(preds[i], [0, 0, 0])[1] += 1

            # False negative : label manqué (aucune prédiction correspondante voisine)
            if labels[i] > 0 and labels[i] not in preds[lo:hi]:
                f1_event.setdefault(labels[i], [0, 0, 0])[2] += 1

        # ---- Edit score (séquences collapsées, 0 retirés) ----
        gt = [k for k, _ in groupby(labels) if k != 0]
        pred = [k for k, _ in groupby(preds) if k != 0]
        edit_scores.append(edit_score(pred, gt))

    # ---- F1evt : macro-moyenne sur les types d'événements observés ----
    f1, count = 0.0, 0
    for value in f1_event.values():
        if sum(value) == 0:
            continue
        precision = value[0] / (value[0] + value[1] + 1e-10)
        recall = value[0] / (value[0] + value[2] + 1e-10)
        f1 += 2 * precision * recall / (precision + recall + 1e-10)
        count += 1
    f1 = f1 / count if count > 0 else 0.0

    mean_edit = sum(edit_scores) / len(edit_scores) if edit_scores else 0.0

    out = {'edit': mean_edit, 'f1_evt': f1}
    if return_per_video:
        out['edit_per_video'] = edit_scores
    return out


# ---------------------------------------------------------------------------
# 3) Helpers pour PASSER de scores bruts -> séquences d'entiers (côté F3Set)
#    (à utiliser seulement si tu pars des scores fine/coarse par frame)
# ---------------------------------------------------------------------------
def multihot_to_int(fine_binary_row):
    """Encode un vecteur multi-hot binaire (0/1) en entier, comme UMEG-Net :
        int(''.join(str(x) for x in row), 2)
    L'ordre des colonnes DOIT être celui du elements.txt officiel de F3Set."""
    return int(''.join(str(int(x)) for x in fine_binary_row), 2)


def decode_f3set_tennis(fine_scores, coarse_pred):
    """Décodage fine spécifique f3set-tennis, identique à UMEG-Net `evaluate()`.

    ATTENTION : suppose un vocabulaire de 29 éléments dans l'ordre EXACT de
    F3Set (les groupes d'indices ci-dessous sont codés en dur). Si ton
    build_element_vocab produit un autre ordre, ce décodage est invalide.

    Args:
        fine_scores : np.ndarray [T, 29], scores sigmoïdes fine par frame.
        coarse_pred : np.ndarray [T], 0/1, prédiction fond/avant-plan par frame.
    Returns:
        preds : np.ndarray [T] d'entiers d'événements (0 = fond), déjà gatés coarse.
    """
    fine_scores = np.asarray(fine_scores)
    coarse_pred = np.asarray(coarse_pred)
    T = fine_scores.shape[0]
    fine_pred = np.zeros_like(fine_scores, dtype=int)

    for i in range(T):
        for start, end in [[0, 2], [2, 5], [5, 8], [16, 24], [25, 29]]:
            max_idx = np.argmax(fine_scores[i, start:end])
            fine_pred[i, start + max_idx] = 1
        # cas spécial "approach" (classe unique, seuil 0.5)
        if fine_scores[i, 24] > 0.5:
            fine_pred[i, 24] = 1
        # si la frame n'est pas un service, prédire les autres groupes
        if fine_pred[i, 5] != 1:
            for start, end in [[8, 10], [10, 16]]:
                max_idx = np.argmax(fine_scores[i, start:end])
                fine_pred[i, start + max_idx] = 1

    # ne garder les prédictions fine que sur les frames avant-plan
    fine_pred = coarse_pred[:, None] * fine_pred

    preds = np.array([multihot_to_int(row) for row in fine_pred], dtype=np.int64)
    preds = coarse_pred * preds  # gating final (redondant mais fidèle à l'original)
    return preds


def labels_to_int_seq(fine_label):
    """Convertit la vérité terrain multi-hot [T, C] en séquence d'entiers [T],
    exactement comme UMEG-Net (labels = binaire -> int, sans gating coarse)."""
    fine_label = np.asarray(fine_label)
    return np.array([multihot_to_int(row) for row in fine_label], dtype=np.int64)


# ---------------------------------------------------------------------------
# 4) Petit exemple d'utilisation
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Exemple jouet : 1 vidéo, séquences frame-level d'entiers déjà décodées.
    # 0 = fond ; 5, 12 = deux types d'événements.
    gt   = [[0, 0, 5, 0, 0, 12, 0, 0, 5, 0]]
    pred = [[0, 5, 0, 0, 0, 12, 0, 0, 0, 5]]  # 1er event décalé de 1 frame, dernier de 1

    res = compute_edit_and_f1evt(pred, gt, delta=1, return_per_video=True)
    print("Edit score :", round(res['edit'], 2))
    print("F1evt      :", round(res['f1_evt'], 4))
    print("Edit/vidéo :", [round(x, 2) for x in res['edit_per_video']])
