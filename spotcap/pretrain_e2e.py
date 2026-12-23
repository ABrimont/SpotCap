#!/usr/bin/env python3
"""
pretrain_e2e.py
================
Pré-entraînement de bout en bout sur FENÊTRES de 256 frames :
    frames (uint8) -> ViT-S (DINOv2, lr bas) -> AttnPool 2560 (= hidden_size du LLM) -> Qwen3-4B (LoRA)
    (SpotCap_GT : l'AttnPool sort directement au format du LLM, proj_visual = identité ;
     --pool_dim 2048 --proj mlp redonne l'architecture historique)
Loss = coarse + lam_group*group (têtes de spotting sur les états visuels du LLM)
       + lam_cap*cap (Q&A de fenêtre variées, cf. window_qa.py, + vraies captions TE quand la
         fenêtre couvre tout le clip).
Trois learning rates : backbone ViT-S (--lr_backbone), AttnPool (--lr_pool), reste (--lr :
LoRA, MLP, têtes). Warmup linéaire + cosine (par pas d'optimiseur) appliqués à TOUS les groupes.

Éval par epoch : spotting seul, en CLIP ENTIER (jusqu'à --eval_max_frames frames), sur TE-test,
métrique "F3Set vérifiée" (Edit / F1evt) via eval_tennis.run_eval (do_caption=False).

Sortie : <save_dir>/{last,best}/ = encoder.pt (backbone + AttnPool) + LoRA + custom_heads.pt.
"""
import os
import sys
import re
import json
import math
import random
import argparse
import time

import contextlib

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, RandomSampler
from transformers import AutoTokenizer, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DATA = os.path.join(os.path.dirname(HERE), "data")            # <repo>/data (elements.json, GT_TE_*.json)
WORKDIR = os.environ.get("SPOTCAP_WORKDIR", os.getcwd())           # où vivent runs/ et feat_cache_*/

import decord
decord.bridge.set_bridge("torch")

from spotcap.dataset_frames_tennis import FramesTennisDataset, native_indices
from spotcap.model_qwen import UnifiedTennisModel
from spotcap.dataset_tennis_caption import TennisFeatureCaptionDataset
from spotcap.eval_tennis import run_eval
from spotcap.text_modes import build_prefix, clean_caption
from spotcap.window_qa import sample_window_qa

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

# Alias CLI (sans "/", cf. dataset_tennis_caption.py qui construit des noms de fichiers
# stub "{video}__{dino_backbone}_...pt" a partir de ce nom : un id HF brut casserait ca)
# -> id du repo HuggingFace gated correspondant.
_DINOV3_HF_IDS = {
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vits16plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}


# --------------------------------------------------------------------------- #
# encodeur visuel
# --------------------------------------------------------------------------- #
class AttnPool(nn.Module):
    """Copie de mmfuse_MAJ/frames_nommfuser_attn_model.AttnPool (mêmes noms de paramètres)."""
    def __init__(self, dim, n_heads=8, dropout=0.0, out_dim=None):
        super().__init__()
        out_dim = out_dim or dim
        self.q = nn.Parameter(torch.randn(1, 1, out_dim) * out_dim ** -0.5)
        self.ln = nn.LayerNorm(dim)
        if out_dim == dim:
            self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        else:
            self.attn = nn.MultiheadAttention(out_dim, n_heads, dropout=dropout, batch_first=True,
                                              kdim=dim, vdim=dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, tokens):
        N = tokens.shape[0]
        kv = self.ln(tokens)
        q = self.q.expand(N, -1, -1)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return self.out_norm(out.squeeze(1))


class TokenRefineLayer(nn.Module):
    """Bloc transformer pre-LN (self-attn + FFN) applique a la sequence de tokens
    DINOv2 AVANT l'AttnPool final, pour approfondir l'extraction visuelle sans
    toucher a pool_dim (isole "profondeur" de "dimension de sortie"). Projection
    finale de l'attn et de la FFN initialisee a zero -> le bloc demarre en
    IDENTITE STRICTE (sortie = entree), donc --pool_extra_layers > 0 ne perturbe
    pas l'entrainement au pas 0 ; les poids divergent ensuite progressivement
    de l'identite au fil du training (meme logique que l'init near-identity
    deja utilisee pour eviter l'effondrement vu sur l'essai identity-2560)."""
    def __init__(self, dim, n_heads=8, dropout=0.0, mlp_ratio=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tokens):
        x = self.ln1(tokens)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.mlp(self.ln2(tokens))
        return tokens


class FrameEncoder(nn.Module):
    def __init__(self, backbone="dinov2_vits14", pool_dim=2048, pool_heads=8, chunk=64,
                 grad_ckpt=True, pool_extra_layers=0):
        super().__init__()
        self.chunk = chunk
        self.grad_ckpt = grad_ckpt
        self.kind = "dinov3" if backbone in _DINOV3_HF_IDS else "dinov2"
        if self.kind == "dinov3":
            # ViT HF (patch tokens via last_hidden_state, RoPE spatial interne a la
            # frame, aucun rapport avec le RoPE TEMPOREL applique plus loin, au niveau
            # du LLM, sur les tokens deja poolés un par frame, cf. pretrain_e2e.py docstring
            # et model_qwen.py: UnifiedTennisModel l.494-513).
            self.backbone = AutoModel.from_pretrained(_DINOV3_HF_IDS[backbone])
            dim = self.backbone.config.hidden_size
            self.n_registers = self.backbone.config.num_register_tokens
        else:
            _local_hub_dir = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
            if os.path.isdir(_local_hub_dir):
                # (08/11) evite l'appel reseau vers github.com/.../tree/main/ (juste pour
                # resoudre le nom de la branche par defaut) quand le repo est deja en cache,
                # cet appel peut echouer (ex. HTTP 504) alors que le code est deja present
                # localement et que raw.githubusercontent.com/api.github.com repondent bien.
                self.backbone = torch.hub.load(_local_hub_dir, backbone, source="local")
            else:
                self.backbone = torch.hub.load("facebookresearch/dinov2", backbone)
            dim = self.backbone.embed_dim
        self.extra_layers = nn.ModuleList([TokenRefineLayer(dim, pool_heads)
                                           for _ in range(pool_extra_layers)])
        self.attn_pool = AttnPool(dim, pool_heads, 0.0, out_dim=pool_dim)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)

    def load_spotter(self, path):
        """(31/10) remap_variants : des versions de `transformers` differentes exposent le
        backbone HF DINOv3 a des profondeurs d'imbrication differentes (ex. 'backbone.layer.0...'
        vs 'backbone.model.layer.0...' selon que AutoModel enveloppe ou non le coeur du transformer
        dans un sous-module '.model.', constate empiriquement entre ce venv et celui de
        mmfuse_MAJ, MEMES poids, juste un niveau de nom different). On essaie la cle telle quelle
        PUIS ses variantes avec '.model.' ajoute/retire apres 'backbone.' avant d'abandonner."""
        sd = torch.load(path, map_location="cpu")
        own = self.state_dict()

        def remap_variants(k):
            variants = [k]
            if k.startswith("backbone.") and not k.startswith("backbone.model."):
                variants.append("backbone.model." + k[len("backbone."):])
            elif k.startswith("backbone.model."):
                variants.append("backbone." + k[len("backbone.model."):])
            return variants

        ok = {}
        for k, v in sd.items():
            if not (k.startswith("backbone.") or k.startswith("attn_pool.")):
                continue
            for kk in remap_variants(k):
                if kk in own and own[kk].shape == v.shape:
                    ok[kk] = v
                    break
        self.load_state_dict(ok, strict=False)
        n_pool = sum(1 for k in own if k.startswith("attn_pool."))
        n_pool_ok = sum(1 for k in ok if k.startswith("attn_pool."))
        n_bb = sum(1 for k in own if k.startswith("backbone.")); n_bb_ok = sum(1 for k in ok if k.startswith("backbone."))
        reinit = [k for k in own if k.startswith("attn_pool.") and k not in ok]
        ck_dim = sd["attn_pool.q"].shape[-1] if "attn_pool.q" in sd else None
        print(f"[encoder] init depuis {path} : {len(ok)} tenseurs chargés "
              f"(backbone {n_bb_ok}/{n_bb}, attn_pool {n_pool_ok}/{n_pool}) ; "
              f"réinitialisés car forme différente (AttnPool out_dim {self.attn_pool.q.shape[-1]} vs ckpt {ck_dim}) : {reinit}",
              flush=True)

    def _chunk_fwd(self, x):
        if self.kind == "dinov3":
            # patch tokens seuls : on saute le CLS (index 0) + les n_registers tokens de
            # registre qui precedent toujours les patch tokens dans last_hidden_state (HF).
            last = self.backbone(x).last_hidden_state[:, 1 + self.n_registers:, :]
        else:
            last = self.backbone.get_intermediate_layers(x, n=1, return_class_token=False)[0]
        for layer in self.extra_layers:
            last = layer(last)
        return self.attn_pool(last)

    def forward(self, frames):            # frames uint8 (T,3,H,W) -> (T, pool_dim)
        outs = []
        for s in range(0, frames.shape[0], self.chunk):
            x = frames[s:s + self.chunk].float().div_(255.0)
            x = (x - self.mean) / self.std
            if self.training and self.grad_ckpt and torch.is_grad_enabled():
                outs.append(checkpoint(self._chunk_fwd, x, use_reentrant=False))
            else:
                outs.append(self._chunk_fwd(x))
        return torch.cat(outs, 0)


# --------------------------------------------------------------------------- #
# données d'entraînement : fenêtres + Q&A
# --------------------------------------------------------------------------- #
class WindowQADataset(FramesTennisDataset):
    def __init__(self, json_path, clips_root, vocab_dict, tokenizer, clip_len=256, overlap=64,
                 p_caption=0.3, max_text=96, ref_fps=25.0, text_mode="prompt_meta_memory",
                 qa_cat_filter=None, qa_cat_weights=None):
        super().__init__(json_path, clips_root, vocab_dict, clip_len=clip_len, overlap=overlap,
                         uint8_out=True)
        self.tok = tokenizer
        self.p_caption = p_caption
        self.max_text = max_text
        self.ref_fps = ref_fps
        self.text_mode = text_mode
        self.qa_cat_filter = qa_cat_filter
        self.qa_cat_weights = qa_cat_weights
        self._sep = tokenizer.encode("\n", add_special_tokens=False)
        self._eos = tokenizer.eos_token_id
        self._bos = tokenizer.bos_token_id
        self.n_caption = 0

    def _text(self, clip, T, lo, hi, single_window):
        cap, prefix = "", None
        if single_window and clip.get("caption") and random.random() < self.p_caption:
            prefix = build_prefix(clip, 0, self.text_mode, ("names", "score"), None, 0)
            cap = clean_caption(clip["caption"])
        if prefix is None:
            picked = sample_window_qa(clip, lo, hi, cat_filter=self.qa_cat_filter,
                                      cat_weights=self.qa_cat_weights)
            if picked is None:
                q, a = "How many shots are hit in this clip?", "There are no shots in this clip."
            else:
                q, a = picked
            prefix = f"Tennis clip of {T} frames. Q: {q}\nA:"      # SpotCap_GT : aucun contexte (ni noms, ni score)
            cap = " " + a
        pre = ([self._bos] if self._bos is not None else []) + \
            self.tok.encode(prefix, add_special_tokens=False) + self._sep
        suf = self.tok.encode(cap, add_special_tokens=False)[: self.max_text - 1] + [self._eos]
        ids = pre + suf
        lm = [0] * len(pre) + [1] * len(suf)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(lm, dtype=torch.long)

    def __getitem__(self, s):
        ci, ws = self.samples[s]
        clip = self.clips[ci]
        kept = native_indices(int(clip["num_frames"]), self.stride)
        win_ids = kept[ws: min(ws + self.clip_len, len(kept))]
        T = len(win_ids)
        try:
            frames = self._decode(clip["video"], win_ids)              # uint8 (T,3,H,W)
        except Exception:
            return self[(s + 1) % len(self.samples)]
        coarse, fine = self._labels(clip, np.asarray(win_ids), T)
        ids, lm = self._text(clip, T, int(win_ids[0]), int(win_ids[-1]), len(kept) <= self.clip_len)
        # RoPE temporel réel (28/09) : kept_idx est l'indice de frame natif (stride=1 dans
        # cette fenêtre -> kept_idx[i]-kept_idx[0] == i), converti en "frames à ref_fps
        # équivalent" pour que 2 clips à fps différent (25 vs 29.97 vs 30, cf. distribution
        # data/clean_train.clean.json) codent le même temps réel par la même position RoPE.
        fps = float(clip.get("fps") or self.ref_fps)
        vis_time_pos = (torch.arange(T, dtype=torch.float32)) * (self.ref_fps / fps)
        return {
            "frames": frames,
            "coarse_label": torch.from_numpy(coarse),
            "fine_label": torch.from_numpy(fine),
            "text_ids": ids, "loss_mask": lm,
            "vis_time_pos": vis_time_pos,
            "kept_idxs": torch.tensor(win_ids, dtype=torch.long),
        }


# --------------------------------------------------------------------------- #
# éval spotting en clip entier
# --------------------------------------------------------------------------- #
class _EvalFrames(Dataset):
    def __init__(self, clips, root, crop, max_frames):
        self.clips, self.root, self.crop, self.maxf = clips, root, crop, max_frames

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        c = self.clips[i]
        try:
            vr = decord.VideoReader(os.path.join(self.root, c["video"] + ".mp4"),
                                    width=self.crop, height=self.crop)
            n = min(len(vr), int(c["num_frames"]), self.maxf)
            fr = vr.get_batch(list(range(n))).permute(0, 3, 1, 2).contiguous()
            return {"i": i, "frames": fr}
        except Exception as e:
            print(f"[eval] échec décodage {c['video']}: {e}")
            return {"i": i, "frames": None}


class _DictEval:
    """Imite l'interface de TennisFeatureCaptionDataset utilisée par run_eval, avec des
    features calculées à la volée par l'encodeur courant.

    vis_time_pos (fix rope-eval, porté de SpotCap_MAJ le 14/10) : le training (WindowQADataset)
    calcule et passe toujours vis_time_pos au forward (RoPE temporel réel) ; cette éval périodique
    ne le faisait jamais -> mismatch train/éval qui sous-estimait les métriques affichées pendant
    l'entraînement. On le calcule ici de la même façon que WindowQADataset."""
    def __init__(self, base, feats, ref_fps=25.0):
        self.base, self.feats, self.ref_fps = base, feats, ref_fps
        self.clips, self.elem2idx, self.C = base.clips, base.elem2idx, base.C

    def __len__(self):
        return len(self.clips)

    def eval_prefix_ids(self, k):
        return self.base.eval_prefix_ids(k)

    def _get(self, k):
        f = self.feats[k]
        T = f.shape[0]
        fps = float(self.clips[k].get("fps") or self.ref_fps)
        vis_time_pos = torch.arange(T, dtype=torch.float32) * (self.ref_fps / fps)
        return {"feature": f, "kept_idxs": torch.arange(T), "vis_time_pos": vis_time_pos}


@torch.no_grad()
def eval_spot_fullclip(encoder, model, base_eval, args, device, tokenizer):
    encoder.eval(); model.eval()
    clips = base_eval.clips
    if args.eval_clips:
        clips = clips[:args.eval_clips]
    dl = DataLoader(_EvalFrames(clips, args.clips_root, 224, args.eval_max_frames), batch_size=None,
                    shuffle=False, num_workers=args.eval_workers, prefetch_factor=2)
    feats = {}
    t0 = time.time()
    for it in dl:
        if it["frames"] is None:
            feats[it["i"]] = torch.zeros(1, args.pool_dim, dtype=torch.float16)
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = encoder(it["frames"].to(device, non_blocking=True))
        feats[it["i"]] = f.half().cpu()
    print(f"[eval] features encodées ({len(feats)} clips, {time.time()-t0:.0f}s)")
    view = _DictEval(base_eval, feats, ref_fps=args.ref_fps)
    view.clips = clips
    ev = run_eval(model, view, tokenizer, device=device, deltas=(2, 4), nms_window=args.nms_window,
                  do_caption=True, eval_batch_size=args.eval_batch_size, cap_max=args.eval_cap_clips or None,
                  temporal_rope=not args.no_rope)       # fix rope-eval (14/10) : même RoPE temporel qu'à l'entraînement
    return ev


# --------------------------------------------------------------------------- #
def get_args():
    p = argparse.ArgumentParser()
    D = os.environ.get("SPOTCAP_DATA", REPO_DATA)
    p.add_argument("--train_json", default=f"{D}/GT_TE_train_corrected.json")
    p.add_argument("--test_json", default=f"{D}/GT_TE_test_corrected.json")
    p.add_argument("--clips_root", default=os.environ.get("SPOTCAP_CLIPS_ROOT", "data/output_clips"))
    p.add_argument("--elements", default=os.path.join(REPO_DATA, "elements.json"))
    p.add_argument("--feat_cache", default=os.path.join(os.path.dirname(REPO_DATA), "feat_cache_stub_test"),
                   help="sert seulement à LISTER les clips de test (fichiers vides {video}__dinov2_vits14_s1_m2048.pt) : "
                        "feat_cache_stub_test = les 4 836 clips de GT_TE_test.json (Ruud-Alcaraz re-découpé inclus)")
    p.add_argument("--qwen", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--backbone", default="dinov2_vits14",
                   help="dinov2_vits14/vitb14/... (torch.hub) ou dinov3_vits16/vits16plus/vitb16 "
                        "(HF gated, cf. _DINOV3_HF_IDS, necessite --proj mlp, l'init tennis "
                        "existante n'est pas transferable au backbone, cf. --init_encoder)")
    p.add_argument("--eval_feat_backbone", default=None,
                   help="(25/10) tag utilise SEULEMENT pour que TennisFeatureCaptionDataset(base_eval) "
                        "retrouve les fichiers stub de --feat_cache (vides, ne servent qu'a LISTER "
                        "les clips de test/construire elem2idx+eval_prefix_ids ; eval_spot_fullclip "
                        "ignore ensuite ces 'features' et reencode les frames brutes en live avec "
                        "l'encodeur reellement entraine -> aucune perte de signal a decoupler ce tag "
                        "de --backbone). Defaut (None) = --backbone (comportement d'avant inchange). "
                        "A mettre a dinov2_vits14 pour un run --backbone dinov3_* : feat_cache_stub_test/ "
                        "ne contient que des stubs nommes ..._dinov2_vits14_..., sinon 0 clip retrouve.")
    p.add_argument("--pool_extra_layers", type=int, default=0,
                   help="nb de blocs transformer (self-attn+FFN, zero-init -> identite au pas 0) "
                        "ajoutes sur la sequence de tokens DINOv2 avant l'AttnPool final")
    p.add_argument("--pool_dim", type=int, default=2560,
                   help="dimension de sortie de l'AttnPool ; 2560 = hidden_size de Qwen3-4B (tokens visuels directement au format du LLM)")
    p.add_argument("--proj", default="auto", choices=["auto", "identity", "mlp", "mlp_gated"],
                   help="adaptateur visuel dans le LLM : identity si pool_dim == hidden_size (défaut auto), "
                        "mlp = historique (Linear-GELU-LayerNorm-Linear, sans residu), mlp_gated (31/10) = "
                        "meme MLP mais x + gate*mlp(x) avec gate scalaire zero-init, exige pool_dim == "
                        "hidden_size comme identity, mais apprend une deviation progressive au lieu du passage brut.")
    p.add_argument("--no_pool_rescale", action="store_true",
                   help="ne pas initialiser le gain du LayerNorm de sortie de l'AttnPool à l'échelle RMS des embeddings du LLM (proj identity)")
    p.add_argument("--best_metric", default="edit", choices=["edit", "cider"],
                   help="(08/11) critere de selection de best/ : 'edit' (defaut, cf. f3set_verified) ou 'cider' "
                        "(caption CIDEr), a utiliser avec --no_spot, ou Edit reste a 0.0 a toutes les epochs "
                        "et best/ ne fait alors que suivre la DERNIERE epoch (cf. commentaire is_best ci-dessous), "
                        "pas la meilleure.")
    p.add_argument("--qlora", action="store_true",
                   help="(25/10) charge le LLM de base en 4-bit (bitsandbytes nf4) au lieu de bf16 avant d'attacher "
                        "le LoRA, libere de la VRAM sur les poids geles, pas un gain de qualite en soi.")
    p.add_argument("--init_model", default=None,
                   help="dossier (best/ ou last/ d'un run pretrain_e2e) : charge encodeur + LoRA + MLP + têtes ; "
                        "l'optimiseur et le scheduler repartent de zéro (nouveau cycle warmup+cosine)")
    p.add_argument("--cap_prob", type=float, default=1.0,
                   help="proportion de fenêtres sur lesquelles la loss de captioning est calculée "
                        "(les autres : spotting seul, texte réduit à 1 token -> plus rapide)")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--init_encoder", default=None,
                   help="ckpt spotter (backbone + attn_pool), ex. frames_nommfuser_pool2048_init_tennisexpert/best.pt")
    p.add_argument("--lora_r", type=int, default=256)
    p.add_argument("--lora_alpha", type=int, default=512)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--clip_len", type=int, default=256)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--p_caption", type=float, default=0.3)
    p.add_argument("--ref_fps", type=float, default=25.0,
                   help="RoPE temporel réel : fps de référence auquel toutes les positions "
                        "visuelles sont ramenées (cf. WindowQADataset.vis_time_pos, 28/09)")
    p.add_argument("--no_rope", action="store_true",
                   help="désactive le RoPE temporel (vis_time_pos jamais passé au forward, ni en training ni en éval)")
    p.add_argument("--spot_weight", type=float, default=1.0)
    p.add_argument("--cap_weight", type=float, default=1.0)
    p.add_argument("--text_mode", default="prompt_meta_memory",
                   help="passe a prompt_minimal pour le prefix 'vraie legende' (single_window),"
                        " ignore pour les Q&A par fenetre, deja minimales")
    p.add_argument("--qa_categories", default=None,
                   help="(25/10, focus fin de point) liste separee par des virgules de categories "
                        "window_qa a tirer (cf. window_qa.generate_window_qa : count,serve,end,"
                        "describe,player_count,sequence,presence). None (defaut) = toutes, inchange. "
                        "Ex. --qa_categories end -> uniquement les questions winner/forced-err/"
                        "unforced-err/who-wins, pour un fine-tuning cible sur l'axe 'result' (le plus "
                        "faible du spotting, cf. accuracy par axe).")
    p.add_argument("--qa_cat_weights", default=None,
                   help="(31/10) poids de tirage par categorie window_qa, format 'cat:poids,cat:poids' "
                        "(ex. 'serve:2,end:2' -> 2x plus de chances que les autres categories, qui "
                        "restent a 1 par defaut). None (defaut) = tirage uniforme, inchange. Le tirage "
                        "reste limite aux categories APPLICABLES sur la fenetre (cf. sample_window_qa).")
    p.add_argument("--no_spot", action="store_true",
                   help="force spot_on=False (captioning pur, comme train_curriculum_te_qa.py)")
    p.add_argument("--no_bidir", action="store_true",
                   help="(6/11, ablation) desactive l'attention bidirectionnelle sur le bloc visuel "
                        "(cf. bidir_attn.py) -> UnifiedTennisModel(bidir=False), le LLM retombe sur "
                        "son masquage causal standard (frame i ne voit que 0..i, comme le texte). "
                        "Defaut (absent) = bidir=True, inchange.")
    p.add_argument("--freeze_backbone", action="store_true",
                   help="gele le backbone (poids generiques fixes) EN PERMANENCE, seuls AttnPool, "
                        "le MLP projecteur et LoRA restent entrainables")
    p.add_argument("--freeze_backbone_epoch0", action="store_true",
                   help="(25/10, DINOv3) gele le backbone SEULEMENT pendant l'epoch 0 (AttnPool/MLP "
                        "proj a froid + backbone neuf ensemble -> collapse deja observe), degele a "
                        "partir de l'epoch 1 avec son propre warmup+cosine (cf. --llrd_decay). "
                        "Ignore si --freeze_backbone (gel permanent) est aussi passe.")
    p.add_argument("--freeze_backbone_steps", type=int, default=0,
                   help="(31/10) comme --freeze_backbone_epoch0 mais en PAS D'OPTIMISEUR exacts "
                        "plutot qu'en epoch entiere (utile si --windows_per_epoch/--acc_grad_iter "
                        "changent le nombre de pas/epoch, ex. clip_len reduit). >0 -> prioritaire sur "
                        "--freeze_backbone_epoch0 (ignore ce dernier si les deux sont passes). "
                        "0 (defaut) = inchange, comportement pilote par --freeze_backbone_epoch0 seul.")
    p.add_argument("--llrd_decay", type=float, default=1.0,
                   help="(25/10, DINOv3) layer-wise LR decay du backbone : la derniere couche (et la "
                        "norme finale) recoit --lr_backbone plein, chaque couche plus profonde est "
                        "multipliee par ce facteur (0.8 recommande pour DINOv3 ViT-S+/16, 12 couches "
                        "-> couche 0 a lr_backbone*0.8^11≈0.086x, embeddings a 0.8^12≈0.069x). "
                        "1.0 (defaut) = inchange, un seul groupe 'backbone' comme avant. "
                        "Actif seulement si le backbone expose des noms de parametres 'layer.N.' "
                        "(HF ViT, ex. dinov3_*), sans effet sur torch.hub dinov2_*.")
    p.add_argument("--group_reduce", default="mean", choices=["mean", "sum"],
                   help="mean (défaut) dilue le signal de spot par ~8 (n_terms) vs le spotter "
                        "Mamba qui SOMME ; sum = même magnitude que Mamba à spot_weight=1.0 (28/09)")
    p.add_argument("--group_axis_weights", default=None,
                   help="(31/10) poids par axe de la group_loss, format 'axe:poids,axe:poids' (axes : "
                        "side,court,type,dir,result,hand,tech,flags ; absent du dict -> poids 1.0). "
                        "Ex. 'result:2,type:2,side:2' -> ces 3 axes pesent 2x plus dans la moyenne des "
                        "termes de la group_loss, sans toucher aux autres. None (defaut) = inchange.")
    p.add_argument("--fg_weight", type=float, default=5.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--lr_pool", type=float, default=5e-5)
    p.add_argument("--lr_min_ratio", type=float, default=0.05)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--acc_grad_iter", type=int, default=16)
    p.add_argument("--num_epochs", type=int, default=4)
    p.add_argument("--windows_per_epoch", type=int, default=0, help="0 = toutes les fenêtres")
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--eval_workers", type=int, default=6)
    p.add_argument("--eval_max_frames", type=int, default=2048)
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--eval_clips", type=int, default=0, help="0 = tous les clips de test listés (4 836 avec feat_cache_stub_test)")
    p.add_argument("--eval_cap_clips", type=int, default=200,
                   help="nb de clips sur lesquels la génération texte (réponse Q&A / légende) est évaluée pendant l'éval périodique ; "
                        "le spotting est évalué sur tous les clips. 0 = tous (lent : ~1 h par éval)")
    p.add_argument("--nms_window", type=int, default=2)
    p.add_argument("--enc_chunk", type=int, default=64)
    p.add_argument("--no_enc_ckpt", action="store_true", help="désactive le checkpointing de l'encodeur")
    p.add_argument("--no_llm_ckpt", action="store_true")
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save_dir", required=True)
    return p.parse_args()


def load_ckpt_inplace(path, encoder, model, device):
    """Charge encodeur + adaptateur LoRA + MLP/têtes DANS les modules existants (les paramètres
    restent les mêmes objets, donc restent entraînables et déjà dans l'optimiseur).
    NB : UnifiedTennisModel.load() remplace self.qwen par un PeftModel.from_pretrained (adaptateur
    gelé par défaut + paramètres différents de ceux de l'optimiseur) -> inadapté à la reprise."""
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    encoder.load_state_dict(torch.load(os.path.join(path, "encoder.pt"), map_location=device))
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model.qwen, sd)
    ck = torch.load(os.path.join(path, "custom_heads.pt"), map_location=device)
    model.proj_visual.load_state_dict(ck["proj_visual"])
    model.coarse_head.load_state_dict(ck["coarse_head"])
    model.group_heads.load_state_dict(ck["group_heads"])
    n_train = sum(p.requires_grad for p in model.qwen.parameters())
    print(f"[load] {path} : encodeur + LoRA + MLP/têtes chargés ; tenseurs LoRA entraînables : {n_train}")


def save_ckpt(path, encoder, model):
    os.makedirs(path, exist_ok=True)
    torch.save(encoder.state_dict(), os.path.join(path, "encoder.pt"))
    model.save(path)


def llrd_backbone_groups(encoder, lr_backbone, llrd_decay):
    """Groupes de parametres du backbone avec layer-wise LR decay (HF ViT seulement, noms
    '...layer.N....'). rank=0 (lr plein) = derniere couche ET la norme finale (celle qui nourrit
    directement l'AttnPool) ; rank augmente en remontant vers l'entree ; les embeddings recoivent
    un rank de plus que la 1ere couche (encore un cran en dessous)."""
    named = list(encoder.backbone.named_parameters())
    n_layers = 0
    for n, _ in named:
        m = re.search(r"layer\.(\d+)\.", n)
        if m:
            n_layers = max(n_layers, int(m.group(1)) + 1)
    buckets = {}
    for n, p in named:
        m = re.search(r"layer\.(\d+)\.", n)
        if m:
            rank = n_layers - 1 - int(m.group(1))
        elif n.startswith("embeddings."):
            rank = n_layers
        else:
            rank = 0        # norme finale (apply_layernorm) ou tout param hors layer/embeddings
        buckets.setdefault(rank, []).append(p)
    groups = [{"params": params, "lr": lr_backbone * (llrd_decay ** rank), "name": f"bb_r{rank}"}
              for rank, params in sorted(buckets.items())]
    return groups, n_layers


def main():
    args = get_args()
    # (31/10) DDP : actif si lance via torchrun --nproc_per_node=N (torchrun exporte RANK/
    # LOCAL_RANK/WORLD_SIZE) ; sinon comportement mono-GPU strictement inchange (distributed=False,
    # rank=0, world_size=1, toutes les conditions "if distributed" sont des no-op).
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank(); world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        print(f"[ddp] rank={rank}/{world_size} local_rank={local_rank}", flush=True)
    else:
        rank, world_size, local_rank = 0, 1, 0
    is_main = rank == 0
    # seed DIFFERENTE par rank (sinon chaque rank tirerait EXACTEMENT les memes fenetres/questions
    # window_qa -> aucun interet a avoir 2 GPU). Le rang 0 garde le seed d'origine pour ne rien
    # changer au comportement mono-GPU (world_size=1 -> seed + 0 = seed).
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    device = "cuda"
    if is_main:
        os.makedirs(args.save_dir, exist_ok=True)
    if distributed:
        dist.barrier()   # attend que le rang 0 ait cree save_dir avant que les autres ne l'utilisent

    tok = AutoTokenizer.from_pretrained(args.qwen)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    vocab_dict = json.load(open(args.elements))
    if isinstance(vocab_dict, list):
        vocab_dict = {t: i for i, t in enumerate(vocab_dict)}
    vocab_list = sorted(vocab_dict, key=lambda k: vocab_dict[k])

    qa_cat_filter = [c.strip() for c in args.qa_categories.split(",")] if args.qa_categories else None
    qa_cat_weights = None
    if args.qa_cat_weights:
        qa_cat_weights = {}
        for part in args.qa_cat_weights.split(","):
            k, v = part.split(":")
            qa_cat_weights[k.strip()] = float(v)
    ds = WindowQADataset(args.train_json, args.clips_root, vocab_dict, tok,
                         clip_len=args.clip_len, overlap=args.overlap, p_caption=args.p_caption,
                         ref_fps=args.ref_fps, text_mode=args.text_mode, qa_cat_filter=qa_cat_filter,
                         qa_cat_weights=qa_cat_weights)
    if qa_cat_filter:
        print(f"[data] window_qa restreint aux categories : {qa_cat_filter}", flush=True)
    if qa_cat_weights:
        print(f"[data] window_qa poids par categorie : {qa_cat_weights}", flush=True)
    # FIX 9/10 : text_mode manquait -> retombait sur prompt_meta_memory meme pour les
    # runs --text_mode prompt_minimal (mismatch train/eval pendant l'eval periodique,
    # affecte potentiellement la selection du checkpoint "best").
    base_eval = TennisFeatureCaptionDataset(args.test_json, args.feat_cache, tok, vocab_list,
                                            dino_backbone=args.eval_feat_backbone or args.backbone,
                                            text_mode=args.text_mode)
    # N est le nombre de fenetres vues PAR RANG et par epoch (pas un total partage) : avec
    # --nproc_per_node=2, chaque rang tire ses propres fenetres aleatoires (cf. le seed+rank
    # plus haut, qui diversifie le flux RNG global utilise par defaut par RandomSampler ici,
    # sans generator explicite) -> 2x plus de fenetres VUES AU TOTAL par epoch a N inchange,
    # ou meme total par epoch en divisant N par world_size a la ligne de commande.
    N = args.windows_per_epoch or len(ds)
    sampler = RandomSampler(ds, replacement=False, num_samples=N)
    loader = DataLoader(ds, batch_size=None, sampler=sampler, num_workers=args.num_workers,
                        prefetch_factor=2, persistent_workers=True, pin_memory=True)

    encoder = FrameEncoder(args.backbone, args.pool_dim, chunk=args.enc_chunk,
                           grad_ckpt=not args.no_enc_ckpt,
                           pool_extra_layers=args.pool_extra_layers).to(device)
    if args.init_encoder:
        encoder.load_spotter(args.init_encoder)
    if args.freeze_backbone:
        for p in encoder.backbone.parameters():
            p.requires_grad = False
        print("[encoder] backbone GELE EN PERMANENCE, "
              "seuls AttnPool + MLP + LoRA sont entraines", flush=True)
    elif args.freeze_backbone_epoch0 or args.freeze_backbone_steps > 0:
        for p in encoder.backbone.parameters():
            p.requires_grad = False
        if args.freeze_backbone_steps > 0:
            print(f"[encoder] backbone GELE pour les {args.freeze_backbone_steps} premiers pas "
                  f"d'optimiseur (AttnPool/MLP a froid + backbone neuf ensemble -> collapse deja "
                  f"observe sur ce repo), degele ensuite", flush=True)
        else:
            print("[encoder] backbone GELE pour l'epoch 0 seulement (AttnPool/MLP a froid + backbone "
                  "neuf ensemble -> collapse deja observe sur ce repo), degele a partir de l'epoch 1",
                  flush=True)
    group_axis_weights = None
    if args.group_axis_weights:
        group_axis_weights = {}
        for part in args.group_axis_weights.split(","):
            k, v = part.split(":")
            group_axis_weights[k.strip()] = float(v)
        print(f"[model] group_loss poids par axe : {group_axis_weights}", flush=True)
    model = UnifiedTennisModel(qwen_name=args.qwen, vis_dim=args.pool_dim, n_classes=len(vocab_list),
                               lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                               lora_dropout=args.lora_dropout, fg_weight=args.fg_weight,
                               lam_group=args.spot_weight, lam_cap=args.cap_weight,
                               group_reduce=args.group_reduce, proj=args.proj, qlora=args.qlora,
                               group_axis_weights=group_axis_weights, bidir=not args.no_bidir).to(device)
    if model.proj_kind in ("identity", "mlp_gated") and not args.no_pool_rescale and not args.init_model and not args.resume:
        # Sans MLP (identity), ou avec mlp_gated AU PREMIER PAS (gate=0 -> sortie = entree, meme
        # cas), les tokens visuels entrent tels quels dans le flux residuel du LLM : on aligne
        # leur échelle (LayerNorm de sortie -> variance 1 par feature) sur celle des embeddings de
        # tokens texte (RMS ~ 0.02) en initialisant le gain du LayerNorm de sortie de l'AttnPool.
        with torch.no_grad():
            emb_rms = model.embed.weight.float().pow(2).mean().sqrt().item()
            encoder.attn_pool.out_norm.weight.fill_(emb_rms)
        print(f"[encoder] AttnPool.out_norm.weight initialisé à {emb_rms:.4f} (RMS des embeddings du LLM)", flush=True)
    if args.init_model:
        load_ckpt_inplace(args.init_model, encoder, model, device)
    if not args.no_llm_ckpt:
        model.gc_enable()

    # Note : bb N'EST PLUS filtre par requires_grad (c'etait sans effet pratique avec
    # --freeze_backbone puisque AdamW ignore silencieusement un param dont .grad est None ;
    # garder TOUJOURS le backbone dans ses groupes est indispensable pour --freeze_backbone_epoch0,
    # sinon le degel a l'epoch 1 ne remettrait a jour aucun groupe de l'optimiseur).
    has_hf_layers = any(re.search(r"layer\.\d+\.", n) for n, _ in encoder.backbone.named_parameters())
    if args.llrd_decay != 1.0 and has_hf_layers:
        bb_groups, n_bb_layers = llrd_backbone_groups(encoder, args.lr_backbone, args.llrd_decay)
        lo, hi = min(g["lr"] for g in bb_groups), max(g["lr"] for g in bb_groups)
        print(f"[llrd] backbone {n_bb_layers} couches, decay={args.llrd_decay:g} -> "
              f"{len(bb_groups)} groupes LR (de {lo:.2e} a {hi:.2e})")
    else:
        if args.llrd_decay != 1.0:
            print(f"[llrd] --llrd_decay={args.llrd_decay:g} ignore : backbone sans noms "
                  f"'layer.N.' (dinov2_* via torch.hub), un seul groupe 'backbone' comme avant")
        bb_groups = [{"params": [p for n, p in encoder.named_parameters() if n.startswith("backbone.")],
                      "lr": args.lr_backbone, "name": "backbone"}]
    bb_names = {g["name"] for g in bb_groups}
    pool = [p for n, p in encoder.named_parameters()
            if n.startswith("attn_pool.") or n.startswith("extra_layers.")]
    rest = [p for p in model.parameters() if p.requires_grad]
    groups = bb_groups + [{"params": pool, "lr": args.lr_pool, "name": "pool"},
                          {"params": rest, "lr": args.lr, "name": "llm_lora_mlp_heads"}]
    for g in groups:
        print(f"[params] {g['name']}: {sum(p.numel() for p in g['params'])/1e6:.1f}M (lr {g['lr']:g})")
    # Pas de filtre requires_grad ici non plus : clip_grad_norm_ ignore deja silencieusement
    # tout param dont .grad est None (backbone gele a l'epoch 0), et on veut que le backbone
    # soit bien clippe une fois degele a l'epoch 1 sans reconstruire cette liste.
    trainable = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(N / args.acc_grad_iter)
    total_steps = steps_per_epoch * args.num_epochs
    warm = max(1, int(args.warmup_frac * total_steps))

    def factor(step):
        if step < warm:
            return 0.01 + 0.99 * step / warm
        f = (step - warm) / max(1, total_steps - warm)
        return args.lr_min_ratio + (1 - args.lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))

    # (31/10) cutoff unifie : --freeze_backbone_steps (pas exacts) prioritaire sur
    # --freeze_backbone_epoch0 (epoch entiere) si les deux sont passes ; 0 = aucun gel temporaire.
    bb_cutoff = args.freeze_backbone_steps if args.freeze_backbone_steps > 0 else (
        steps_per_epoch if args.freeze_backbone_epoch0 else 0)

    def bb_factor(step):
        """Schedule PROPRE au backbone quand bb_cutoff > 0 : gele (facteur=0, sans effet puisque
        requires_grad=False) pendant les bb_cutoff premiers pas, puis son propre warmup+cosine a
        partir du degel, plutot que d'heriter du schedule global deja partiellement decay a ce
        moment-la (ce que ferait `factor` tel quel si on le reutilisait bêtement pour le backbone)."""
        if bb_cutoff <= 0:
            return factor(step)
        if step < bb_cutoff:
            return 0.0
        s = step - bb_cutoff
        total_bb = max(1, total_steps - bb_cutoff)
        bb_warm = max(1, int(args.warmup_frac * total_bb))
        if s < bb_warm:
            return 0.01 + 0.99 * s / bb_warm
        f = (s - bb_warm) / max(1, total_bb - bb_warm)
        return args.lr_min_ratio + (1 - args.lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))

    lambdas = [bb_factor if g["name"] in bb_names else factor for g in groups]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)
    print(f"[sched] {total_steps} pas d'optimiseur ({steps_per_epoch}/epoch), warmup {warm} pas, "
          f"cosine -> {args.lr_min_ratio:g}x" +
          (f" | backbone : gele {bb_cutoff} pas puis warmup+cosine propre "
           f"({total_steps - bb_cutoff} pas)" if bb_cutoff > 0 else ""))

    history, start_epoch, best = [], 0, -1.0
    meta_path = os.path.join(args.save_dir, "meta.json")
    last_dir = os.path.join(args.save_dir, "last")
    if args.resume and os.path.exists(os.path.join(last_dir, "encoder.pt")):
        load_ckpt_inplace(last_dir, encoder, model, device)
        opt.load_state_dict(torch.load(os.path.join(args.save_dir, "optimizer.pt"), map_location=device))
        meta = json.load(open(meta_path))
        history, best, start_epoch = meta["history"], meta["best"], meta["epoch"] + 1
        for _ in range(start_epoch * steps_per_epoch):
            sched.step()
        print(f"[resume] epoch {start_epoch}, best={best:.2f}")
    # (31/10) bb_frozen suit le degel du backbone en PAS exacts (bb_cutoff, cf. bb_factor plus haut)
    # generalise l'ancien declencheur "epoch == 1" pour fonctionner aussi avec
    # --freeze_backbone_steps (cutoff qui ne tombe pas forcement sur une frontiere d'epoch).
    resumed_steps = start_epoch * steps_per_epoch
    bb_frozen = bb_cutoff > 0 and not args.freeze_backbone and resumed_steps < bb_cutoff
    if bb_cutoff > 0 and not args.freeze_backbone and resumed_steps >= bb_cutoff:
        for p in encoder.backbone.parameters():
            p.requires_grad = True
        print(f"[encoder] resume : pas {resumed_steps} >= cutoff {bb_cutoff} -> backbone deja degele",
              flush=True)

    # (31/10) DDP : encoder/model restent les memes objets PARTOUT ailleurs (save_ckpt, eval,
    # llrd, toggle requires_grad), seuls encoder_fwd/model_fwd (utilises UNIQUEMENT pour le
    # forward de la boucle d'entrainement ci-dessous) sont les wrappers DDP. find_unused_parameters
    # =False car tous les params a requires_grad=True a l'instant du wrap participent au forward
    # (coarse/group toujours calcules si spot_on, cap selon cap_prob, mais cap_on=False utilise
    # quand meme text_ids[:1] donc lm_head voit au moins 1 token -> pas de param "non utilise").
    def wrap_ddp(enc, mdl):
        if not distributed:
            return enc, mdl
        return (DDP(enc, device_ids=[local_rank], find_unused_parameters=False),
                DDP(mdl, device_ids=[local_rank], find_unused_parameters=False))
    encoder_fwd, model_fwd = wrap_ddp(encoder, model)
    # (31/10) DDP : cap_on decide si la branche caption est executee (if cap_on: ... dans
    # UnifiedTennisModel.forward, cf. model_qwen.py), donc la STRUCTURE du graphe autograd, pas
    # juste une valeur. Tire depuis le RNG global `random` (deliberement diversifie par rang via
    # `random.seed(args.seed+rank)` plus haut, pour que chaque rang voie des fenetres/questions
    # DIFFERENTES) ce serait par rang, pas par PAS, deux rangs pourraient executer des graphes
    # differents a la MEME iteration, DDP attendrait alors indefiniment un gradient (embed/lm_head)
    # qu'un rang ne produit jamais -> hang confirme empiriquement (GPU 100% / memoire 0%, aucune
    # progression). cap_rng est un flux SEPARE, seed IDENTIQUE sur tous les rangs (pas +rank) et
    # avance une fois par iteration, meme sequence de decisions cap_on partout, meme en mono-GPU
    # (comportement reproductible en plus, sans effet sur la diversite des FENETRES vues).
    cap_rng = random.Random(args.seed)

    for epoch in range(start_epoch, args.num_epochs):
        encoder.train(); model.train()
        opt.zero_grad(set_to_none=True)
        run = {"coarse": 0.0, "group": 0.0, "cap": 0.0}
        seen, t0 = 0, time.time()
        for i, it in enumerate(loader):
            frames = it["frames"].to(device, non_blocking=True)
            is_sync_step = (i + 1) % args.acc_grad_iter == 0 or (i + 1) == N
            # (31/10) DDP : no_sync() sur les acc_grad_iter-1 premiers pas d'accumulation (pas de
            # tout-reduce de gradients tant qu'on n'a pas fini d'accumuler) ; synchro normale
            # uniquement au pas qui precede opt.step(), comportement identique au mono-GPU cote
            # magnitude du gradient (moyenne sur acc_grad_iter, juste reduite entre rangs en plus).
            with contextlib.ExitStack() as stack:
                if distributed and not is_sync_step:
                    stack.enter_context(encoder_fwd.no_sync())
                    stack.enter_context(model_fwd.no_sync())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feats = encoder_fwd(frames)
                cap_on = cap_rng.random() < args.cap_prob
                text_ids, loss_mask = it["text_ids"], it["loss_mask"]
                if not cap_on:                       # spotting seul : le texte n'influence pas les têtes de spot
                    text_ids, loss_mask = text_ids[:1], torch.zeros(1, dtype=torch.long)
                batch = {"feature": feats.float(), "text_ids": text_ids, "loss_mask": loss_mask,
                         "coarse_label": it["coarse_label"], "fine_label": it["fine_label"],
                         "kept_idxs": it["kept_idxs"], "vis_time_pos": None if args.no_rope else it["vis_time_pos"]}
                out = model_fwd(batch, device, spot_on=not args.no_spot, cap_on=cap_on)
                (out["loss"] / args.acc_grad_iter).backward()
            for k in run:
                run[k] += float(out[k])
            seen += 1
            if is_sync_step:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if bb_frozen and sched.last_epoch >= bb_cutoff:
                    for p in encoder.backbone.parameters():
                        p.requires_grad = True
                    bb_frozen = False
                    if distributed:
                        # (31/10) re-wrap OBLIGATOIRE : DDP enregistre ses hooks de sync de
                        # gradient sur les params a requires_grad=True AU MOMENT DU WRAP ; basculer
                        # requires_grad en cours de route sans re-wrap laisserait les gradients du
                        # backbone fraichement degele non synchronises entre rangs (silencieux, pas
                        # d'erreur, chaque rang continuerait avec SES PROPRES gradients backbone).
                        encoder_fwd, model_fwd = wrap_ddp(encoder, model)
                    print(f"[encoder] backbone DEGELE au pas {sched.last_epoch} "
                          f"(son propre warmup+cosine commence maintenant)" +
                          (" ; DDP re-wrappe" if distributed else ""), flush=True)
            if is_main and seen % args.log_every == 0:
                dt = time.time() - t0
                print(f"[epoch {epoch}] {seen}/{N} | coarse={run['coarse']/seen:.4f} "
                      f"group={run['group']/seen:.4f} cap={run['cap']/seen:.4f} | "
                      f"{seen/dt:.2f} it/s | lr={opt.param_groups[-1]['lr']:.2e} | "
                      f"mem={torch.cuda.max_memory_allocated()/2**30:.1f}Go", flush=True)
        losses = {k: run[k] / max(1, seen) for k in run}
        if is_main:
            print(f"[epoch {epoch}] fin entraînement: coarse={losses['coarse']:.4f} "
                  f"group={losses['group']:.4f} cap={losses['cap']:.4f} ({(time.time()-t0)/60:.0f} min)")

        # (31/10) DDP : eval/checkpoint/JSON UNIQUEMENT sur le rang 0 (ecritures fichier concurrentes
        # sinon) ; barrier() pour que les autres rangs attendent la fin (eval+sauvegarde, potentiellement
        # longues) avant d'attaquer l'epoch suivante, comme ca la boucle reste synchronisee a chaque
        # frontiere d'epoch au lieu de deriver (le prochain backward/sync DDP serait sinon le seul point
        # de resynchronisation implicite, avec un rang 0 tres en retard).
        if not is_main:
            if distributed:
                dist.barrier()
            continue
        if (epoch + 1) % args.eval_every != 0 and epoch != args.num_epochs - 1:
            history.append({"epoch": epoch, "loss": losses})
            save_ckpt(last_dir, encoder, model)
            torch.save(opt.state_dict(), os.path.join(args.save_dir, "optimizer.pt"))
            json.dump({"epoch": epoch, "best": best, "history": history}, open(meta_path, "w"))
            if distributed:
                dist.barrier()
            continue
        ev = eval_spot_fullclip(encoder, model, base_eval, args, device, tok)
        v = ev["f3set_verified"]
        print(f"  [EVAL] spot(TE-test, clip entier) VERIFIE Edit={v['edit']:.2f} F1evt={v['f1_evt']:.2f}%")
        rec = {"epoch": epoch, "loss": losses, "spot_te_verified": v, "spot_te_diag": ev["shots"],
               "caption": ev.get("caption", {})}
        history.append(rec)
        # (06/11) >= au lieu de > : sinon pour --no_spot (edit toujours 0.0) best/ ne depasse jamais
        # l'epoch 0 (0.0 > -1.0 vrai, puis 0.0 > 0.0 faux a toutes les epochs suivantes), avec >=,
        # best/ suit toujours la derniere epoch en cas d'egalite, ce qui est le comportement voulu.
        # (08/11) --best_metric cider : meme principe mais sur le CIDEr caption au lieu d'Edit,
        # a utiliser pour --no_spot, ou Edit reste a 0.0 partout et ne distingue donc aucune epoch.
        if args.best_metric == "cider":
            cur = ev.get("caption", {}).get("CIDEr", -1.0)
        else:
            cur = v["edit"]
        is_best = cur >= best
        if is_best:
            best = cur
            save_ckpt(os.path.join(args.save_dir, "best"), encoder, model)
            print(f"  nouveau meilleur {args.best_metric}={best:.2f} -> best/")
        save_ckpt(last_dir, encoder, model)
        torch.save(opt.state_dict(), os.path.join(args.save_dir, "optimizer.pt"))
        json.dump({"epoch": epoch, "best": best, "history": history}, open(meta_path, "w"))
        with open(os.path.join(args.save_dir, "metrics.json"), "w") as f:
            json.dump({"best_edit": best, "history": history}, f, indent=2)
        if distributed:
            dist.barrier()
    if is_main:
        print(f"Fin. Meilleur Edit = {best:.2f}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
