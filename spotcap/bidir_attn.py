"""
bidir_attn.py
=============
Rend l'attention BIDIRECTIONNELLE sur le bloc de tokens visuels d'un LLM
decoder-only causal (Qwen3), tout en gardant le texte (prompt + caption
générée) causal comme d'habitude. Pattern "prefix-LM" : le préfixe (frames)
peut se regarder dans tous les sens ; le texte après reste autogressif et
voit tout le préfixe + son propre passé.

Pourquoi : diagnostiqué le 16/09, `UnifiedTennisModel` (SpotCap) utilise
`AutoModelForCausalLM`, donc la frame *i* ne pouvait voir QUE les frames
*0..i* (attention causale standard). Pour des axes comme `dir` (direction
du coup) ou `result` (issue de l'échange), l'info décisive arrive souvent
APRES la frame labellisée (trajectoire de balle, fin du point) -> frame *i*
ne pouvait structurellement pas y accéder. `deform2` (Mamba bidirectionnel)
n'a pas cette limite, d'où son score bien meilleur sur ces axes précis
(cf. results.md, 16/09).

Implémentation : `transformers` (5.16.1) expose un mécanisme officiel
(`or_mask_function` sur `create_causal_mask`, prévu "for image tokens
handling") mais il nécessite torch>=2.6 (vmap-based), indisponible ici
(torch 2.5.1). Donc on construit le masque 4D **à la main** (comparaisons
tensorielles simples, aucune dépendance vmap) et on le fournit directement,
`Qwen3Model.forward()` saute toute construction interne dès que
`attention_mask` est déjà un dict `{"full_attention": <mask 4D>}` (chemin
prévu pour les masques précalculés/personnalisés).

Le modèle DOIT être chargé en `attn_implementation="eager"` (cf.
`model_qwen.py`) : c'est le format que ce module produit (biais additif
flottant, 0=attend / -inf=bloque), qui correspond à ce que l'implémentation
eager attend (`eager_mask` dans `masking_utils.py`). Pas de dépendance à
l'implémentation sdpa/flash (plus rapides mais formats de masque
différents, pas nécessaires ici vu la taille des séquences en jeu).

`.generate()` n'est PAS utilisé pour la partie bidirectionnelle : gérer un
masque personnalisé à travers les étapes de décodage incrémental de
`generate()` (qui étend `attention_mask` lui-même à chaque pas, en
supposant un tenseur 2D) est fragile. À la place, `spot_and_caption_batch`
fait un **prefill manuel** (un seul forward avec le masque bidirectionnel
+ cache K/V) suivi d'une **boucle de décodage greedy manuelle** (chaque
nouveau token texte est purement causal vis-à-vis du cache déjà calculé,
aucun masque spécial requis à ce stade, cf. raisonnement dans le docstring
de `build_prefix_mask`).
"""
import torch


def build_prefix_mask(seq_len, vis_start, vis_end, pad_mask_2d, dtype, device):
    """Masque additif flottant (B,1,seq_len,seq_len), 0=attend / -inf=bloque,
    format attendu par l'implémentation "eager" de l'attention (cf.
    `eager_mask` dans transformers/masking_utils.py).

    Règle : autorisé si CAUSAL(q,kv) [kv<=q] OU (q ET kv tous deux dans
    [vis_start[b], vis_end[b]), le bloc visuel du sample b). Une position
    de texte (q >= vis_end) reste donc purement causale (la clause OR ne
    s'active jamais pour elle) ; une position visuelle peut désormais voir
    aussi les frames futures de SON bloc visuel.

    vis_start/vis_end : LongTensor (B,), positions absolues dans la séquence
    [visuel | texte] (varie selon le padding gauche/droite de l'appelant).
    pad_mask_2d : (B, seq_len) 1=position réelle / 0=padding, exclut les
    positions invalides comme clé (kv), peu importe la règle ci-dessus.
    """
    B = vis_start.shape[0]
    idx = torch.arange(seq_len, device=device)
    q = idx.view(1, seq_len, 1)
    kv = idx.view(1, 1, seq_len)
    causal = kv <= q                                            # (1, Lq, Lkv)

    vs = vis_start.view(B, 1, 1)
    ve = vis_end.view(B, 1, 1)
    in_vis_q = (q >= vs) & (q < ve)
    in_vis_kv = (kv >= vs) & (kv < ve)
    bidir_extra = in_vis_q & in_vis_kv                          # (B, Lq, Lkv)

    allow = causal | bidir_extra                                # (B, Lq, Lkv)
    pad_kv = pad_mask_2d.view(B, 1, seq_len).bool()
    allow = allow & pad_kv
    allow = allow.unsqueeze(1)                                  # (B, 1, Lq, Lkv)

    min_val = torch.finfo(dtype).min
    mask = torch.where(allow, torch.zeros((), device=device, dtype=dtype),
                       torch.tensor(min_val, device=device, dtype=dtype))
    return mask


def prefix_attention_dict(seq_len, vis_start, vis_end, pad_mask_2d, dtype, device):
    """Emballe le masque dans le dict que `Qwen3Model.forward()` reconnaît
    comme "déjà préparé" (saute sa propre construction du masque causal)."""
    mask = build_prefix_mask(seq_len, vis_start, vis_end, pad_mask_2d, dtype, device)
    return {"full_attention": mask}


# --------------------------------------------------------------------------- #
# Généralisation multi-segments (1er octobre, mémoire longue façon TennisExpert
# S_t = {(V_i, M_i, C_i)} : plusieurs blocs visuels dans la même séquence, un
# par point mémorisé + un pour le point courant). Chaque bloc visuel est
# bidirectionnel EN SON SEIN SEULEMENT (pas entre blocs différents) ; le texte
# reste purement causal comme avant, generalisation directe de
# build_prefix_mask/prefix_attention_dict (un seul bloc) à N blocs.
# --------------------------------------------------------------------------- #
def build_prefix_mask_multi(seq_len, seg_ids, pad_mask_2d, dtype, device):
    """seg_ids : (B, seq_len) long, >=0 pour une position visuelle (un entier
    distinct par bloc visuel : 0=1er point mémorisé, 1=2e, ..., dernier=point
    courant), -1 pour le texte. Règle : autorisé si CAUSAL(q,kv) OU (seg_ids[q]
    == seg_ids[kv] ET seg_ids[q] >= 0), deux positions du MÊME bloc visuel se
    voient dans les deux sens, le texte et les blocs visuels différents entre
    eux restent purement causaux."""
    B = seg_ids.shape[0]
    idx = torch.arange(seq_len, device=device)
    q = idx.view(1, seq_len, 1)
    kv = idx.view(1, 1, seq_len)
    causal = kv <= q

    sq = seg_ids.view(B, seq_len, 1)
    skv = seg_ids.view(B, 1, seq_len)
    bidir_extra = (sq == skv) & (sq >= 0)

    allow = causal | bidir_extra
    pad_kv = pad_mask_2d.view(B, 1, seq_len).bool()
    allow = allow & pad_kv
    allow = allow.unsqueeze(1)

    min_val = torch.finfo(dtype).min
    mask = torch.where(allow, torch.zeros((), device=device, dtype=dtype),
                       torch.tensor(min_val, device=device, dtype=dtype))
    return mask


def prefix_attention_dict_multi(seq_len, seg_ids, pad_mask_2d, dtype, device):
    mask = build_prefix_mask_multi(seq_len, seg_ids, pad_mask_2d, dtype, device)
    return {"full_attention": mask}
