"""
Dataset for the UNIFIED Qwen2.5-3B tennis model (spotting + captioning).

One sample = one rally clip. Visual input is a PRE-ENCODED DINOv2 ViT-L/14 CLS
feature (offline), never decoded here. Sequence the model consumes:

    [visual_1 .. visual_T | prefix | caption]

  - feature : cached tensor (T_full, 1024) fp16 CPU, one CLS vector per frame,
              where T_full can go up to `cache_maxf` (2048). We keep the LAST
              `max_frames` rows (end of the rally = the decisive point) and
              re-align the original frame indices so event mapping stays correct.
  - prefix  : built per-sample by text_modes.build_prefix (default
              prompt_meta_memory), Qwen tokens. Qwen2.5 has NO bos token.
  - caption : cleaned by text_modes.clean_caption (strips the Metadata blob).

Cache file name (spec §2, NO 'cls' tag, m = cache_maxf):
    {video}__{dino_backbone}_s{stride}_m{cache_maxf}.pt   (e.g. ..._dinov2_vitl14_s1_m2048.pt)

Returns per sample:
  feature (T,1024) fp16   coarse_label (T,)   fine_label (T,C)
  text_ids (L,)   mask_ar (L,)   loss_mask (L,)
  video   num_frames   kept_idxs (T,)
"""
import os
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from spotcap.text_modes import (build_prefix, build_prefix_dynmem, clean_caption,
                        build_memory_index, match_id, build_memory_video_segments,
                        build_long_term_stats_text_from_counts, REORDER_VISUAL, VIS_MARKER,
                        PROMPT_RALLY, annotate_serve_nth)
from spotcap.group_heads import update_stats_from_events, SERVE_IDX, UNFORCED_IDX, _same_score
from spotcap.qa_from_spot import sample_one_qa

REF_FPS = 25.0   # RoPE temporel réel (29/09) : fps de référence, cf. commentaire dans _get()


# --------------------------------------------------------------------------- #
# label vocabulary
# --------------------------------------------------------------------------- #
def parse_label(label):
    """'far_ad_serve_-_-_B_-_in' -> ['far','ad','serve','B','in'] (drop '-')."""
    return [t for t in label.split("_") if t and t != "-"]


def build_element_vocab(train_json_path, save_path):
    if os.path.exists(save_path):
        with open(save_path) as f:
            return json.load(f)
    with open(train_json_path) as f:
        data = json.load(f)
    toks = set()
    for clip in data:
        for ev in clip.get("events", []):
            toks.update(parse_label(ev["label"]))
    vocab = sorted(toks)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(vocab, f, indent=2)
    return vocab


def sample_indices(num_frames, stride, max_frames):
    """Original-frame indices kept by the precompute step. MUST match
    precompute_dinov2.py so cache rows align with these indices."""
    idxs = list(range(0, num_frames, stride))
    if len(idxs) > max_frames:
        sel = np.linspace(0, len(idxs) - 1, max_frames).round().astype(int)
        idxs = [idxs[i] for i in sel]
    return idxs


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class TennisFeatureCaptionDataset(Dataset):
    def __init__(self, json_path, feat_cache, tokenizer, vocab,
                 stride=1, max_frames=256, cache_maxf=2048,
                 dilate_len=2, max_text=96,
                 text_mode="prompt_meta_memory",
                 meta_fields=("names", "score"), memory_turns=0,
                 dino_backbone="dinov2_vitl14",
                 qa_mode=False, mem_frames=0):
        """mem_frames (1er octobre) : si >0, active la mémoire LONGUE façon
        TennisExpert (S_t = {(V_i,M_i,C_i)}), en plus du texte habituel
        (score+légende), on rattache `mem_frames` frames réelles (sous-
        échantillonnées, linspace) de chacun des `memory_turns` points
        précédents. 0 = comportement inchangé (mémoire texte seule).
        Voir UnifiedTennisModel.forward_multi/_pack_multi (model_qwen.py)."""
        """qa_mode : F3Set n'a pas de vraies captions (`clip["caption"]`
        absent), si True, `_build_text` tire une question déterministe
        parmi celles dérivables des `events` (cf. qa_from_spot.py) et
        l'ajoute au prefix, avec la réponse comme cible de la loss. Une
        NOUVELLE question est tirée à chaque appel (donc à chaque fois que
        le clip est vu pendant l'entraînement) -> varie l'exposition sur
        les epochs sans dupliquer le dataset. Connecte enfin spotting et
        captioning sur F3Set (cf. methodo.md, 16/09)."""
        assert feat_cache, "feat_cache is required (features are pre-encoded)"
        assert max_frames <= cache_maxf, "max_frames must be <= cache_maxf"
        with open(json_path) as f:
            all_clips = json.load(f)

        self.feat_cache = feat_cache
        self.tok = tokenizer
        self.vocab = vocab
        self.elem2idx = {e: i for i, e in enumerate(vocab)}
        self.C = len(vocab)
        self.stride = stride
        self.max_frames = max_frames
        self.cache_maxf = cache_maxf
        self.dilate_len = dilate_len
        self.max_text = max_text
        self.dino_backbone = dino_backbone

        self.text_mode = text_mode
        self.meta_fields = tuple(meta_fields)
        self.memory_turns = memory_turns
        self.mem_frames = mem_frames
        self.qa_mode = qa_mode

        # keep only clips whose CLS-feature cache actually exists on disk
        self.clips = [c for c in all_clips
                      if os.path.exists(self._cache_path(c["video"]))]
        n_drop = len(all_clips) - len(self.clips)
        if n_drop:
            print(f"[dataset] {os.path.basename(json_path)}: kept "
                  f"{len(self.clips)}/{len(all_clips)} clips ({n_drop} without cache).")
        assert self.clips, f"no cached features found under {feat_cache}"
        if PROMPT_RALLY:                       # 23/10 : Serve: 1st/2nd depuis le score (train et test)
            annotate_serve_nth(self.clips)
        self._video_to_clip = {c["video"]: c for c in self.clips}

        self._mem_on = (text_mode in ("short_memory", "prompt_meta_memory", "prompt_meta_memory_short_long")
                        and memory_turns > 0)
        self.use_lt = True
        self.mem_index = build_memory_index(self.clips) if self._mem_on else None
        # Scheduled sampling (7 oct) : voir text_modes.build_prefix. Defaut = GT partout.
        self.pred_cache = None
        self.pred_ratio = 0.0
        # Adaptateur audio (23/10) : audio_cache = {video: [(frame, feat (129,) np)]}, features audio
        # (embedding externe d'un classifieur audio de faute, non inclus dans cette release) des
        # services GT, pour l'ENTRAINEMENT de proj_audio. None (defaut) = aucun
        # token audio. Au TEST, c'est clip["_audio_tok"] (meme format, frames PREDITES par la passe de
        # spotting, cf. eval_tennis.predict_winners_from_spot) qui est lu, jamais les events GT.
        self.audio_cache = None

        self._bos = tokenizer.bos_token_id            # None for Qwen2.5
        self._eos = tokenizer.eos_token_id
        self._sep = tokenizer.encode("\n", add_special_tokens=False)

        # Utilisation du mode textuel configuré au lieu d'un 'prompt' statique durci
        base_prefix = build_prefix(self.clips[0], 0, self.text_mode, self.meta_fields, self.mem_index, self.memory_turns)
        self.prefix_ids = self._encode_prefix(base_prefix)
        self.fixed_prefix = (self.text_mode == "prompt_minimal")

    # ----- helpers ----------------------------------------------------------- #
    _MAX_PREFIX_TOKENS = 2048  # garde-fou de dernier recours seulement (jamais
    # atteint en pratique, aucun prompt normal, même avec memory_turns=4, ne
    # dépasse cette longueur). La vraie protection anti-OOM pour memory_turns>0
    # est le gradient checkpointing (`--grad_checkpoint` dans
    # train_curriculum_te_qa.py, model.gc_enable()) : tronquer le prefix pour
    # gagner de la mémoire perdait justement l'info que memory_turns est censé
    # apporter, à ne JAMAIS faire comme solution normale, uniquement ce
    # filet de sécurité extrême.

    def _bos_list(self):
        return [self._bos] if self._bos is not None else []

    def _encode_prefix(self, prefix_text):
        enc = self.tok.encode(prefix_text, add_special_tokens=False)
        if len(enc) > self._MAX_PREFIX_TOKENS:
            enc = enc[-self._MAX_PREFIX_TOKENS:]
        return self._bos_list() + enc + self._sep

    def _encode_prefix_split(self, prefix_text):
        """REORDER_VISUAL (7 oct) : si VIS_MARKER est present dans prefix_text, coupe
        en (pre_ids, post_ids), le bloc visuel s'intercale entre les deux (cf.
        model_qwen._pack_visual_prompt_split). bos colle au tout premier morceau non
        vide (pre si present, sinon post). Pas de marqueur -> pre_ids=[] (equivalent a
        l'ordre d'origine, le visuel reste au debut)."""
        if VIS_MARKER not in prefix_text:
            return [], self._encode_prefix(prefix_text)
        pre_text, post_text = prefix_text.split(VIS_MARKER, 1)
        pre_text = pre_text.rstrip("\n")
        post_text = post_text.lstrip("\n")
        pre_enc = self.tok.encode(pre_text, add_special_tokens=False) if pre_text else []
        post_enc = self.tok.encode(post_text, add_special_tokens=False) if post_text else []
        total = len(pre_enc) + len(post_enc)
        if total > self._MAX_PREFIX_TOKENS:
            # tronque le PASSE (pre) en premier, on garde toujours le point courant
            # (post) entier, comme _encode_prefix tronquait par la gauche.
            over = total - self._MAX_PREFIX_TOKENS
            pre_enc = pre_enc[over:] if over < len(pre_enc) else []
        pre_ids = self._bos_list() + pre_enc + (self._sep if pre_enc else [])
        post_ids = (post_enc if pre_ids else self._bos_list() + post_enc) + self._sep
        return pre_ids, post_ids

    def _cache_path(self, video):
        return os.path.join(
            self.feat_cache,
            f"{video}__{self.dino_backbone}_s{self.stride}_m{self.cache_maxf}.pt")

    # ----- mémoire LONGUE (frames réelles, façon TennisExpert S_t) ---------- #
    def _load_sub_feat(self, video, n_frames):
        """Charge le cache complet d'un clip d'historique et sous-échantillonne
        à n_frames (linspace), coût volontairement faible (8-16 frames vs la
        densité complète du point courant) pour rester gérable en mémoire tout
        en rattachant un vrai signal visuel du point passé, pas seulement son
        texte. Renvoie (feat (n_frames,vis_dim) fp16, idx natifs utilisés) ou
        None si le cache de ce clip est introuvable."""
        path = self._cache_path(video)
        if not os.path.exists(path):
            return None
        feat = torch.load(path, map_location="cpu", weights_only=True)
        if feat.dtype != torch.float16:
            feat = feat.to(torch.float16)
        T = feat.shape[0]
        if T <= n_frames:
            idx = np.arange(T)
        else:
            idx = np.linspace(0, T - 1, n_frames).round().astype(int)
        return feat[idx].contiguous(), idx

    def _get_mem_segments(self, k):
        """Segments de mémoire longue pour le point k (liste ordonnée du plus
        ancien au plus récent), chacun {"feat", "vis_time_pos", "text_ids"}.
        [] si mem_frames<=0 ou mémoire non configurée (comportement par défaut
        inchangé, cf. UnifiedTennisModel.forward(), le chemin existant)."""
        if self.mem_frames <= 0 or self.mem_index is None:
            return []
        descs = build_memory_video_segments(self.clips[k], k, self.mem_index, self.memory_turns)
        out = []
        for d in descs:
            loaded = self._load_sub_feat(d["video"], self.mem_frames)
            if loaded is None:
                continue
            feat, idx = loaded
            hist_clip = self._video_to_clip.get(d["video"])
            fps = float(hist_clip.get("fps") or REF_FPS) if hist_clip else REF_FPS
            vis_time_pos = torch.from_numpy((idx - idx[0]).astype(np.float32)) * (REF_FPS / fps)
            text_ids = torch.tensor(
                self.tok.encode(d["text"], add_special_tokens=False), dtype=torch.long)
            out.append({"feat": feat, "vis_time_pos": vis_time_pos, "text_ids": text_ids})
        return out

    def __len__(self):
        return len(self.clips)

    # ----- tokens audio (23/10) --------------------------------------------- #
    def _audio_tokens(self, clip, idxs_arr):
        """-> (audio_feat (n,129) float32, audio_pos (n,) long = index dans les frames gardees) ou None.
        Source : clip["_audio_tok"] (test : services PREDITS) sinon self.audio_cache[video] (train : services GT).
        Les frames hors de la fenetre gardee (clips tronques a max_frames) sont ignorees."""
        toks = clip.get("_audio_tok")
        if toks is None and self.audio_cache is not None:
            toks = self.audio_cache.get(clip["video"])
        if not toks or len(idxs_arr) == 0:
            return None
        feats, poss = [], []
        for frame, feat in toks:
            p = int(np.argmin(np.abs(idxs_arr - int(frame))))
            if abs(int(idxs_arr[p]) - int(frame)) > 2 * self.stride + 2:       # service hors fenetre gardee
                continue
            feats.append(np.asarray(feat, dtype=np.float32)); poss.append(p)
        if not feats:
            return None
        return torch.from_numpy(np.stack(feats)), torch.tensor(poss, dtype=torch.long)

    def uses_memory(self):
        return self._mem_on

    def match_groups(self):
        """{match_id: [clip indices in chronological order]} for sequential eval."""
        groups = {}
        for i, c in enumerate(self.clips):
            groups.setdefault(match_id(c), []).append(i)
        return groups

    # ----- L_t (TennisExpert) : agrégé depuis les événements GT de TOUT l'historique
    # du match (pas juste les `memory_turns` derniers, L_t est cumulatif sur tout le
    # match, contrairement à S_t qui est une fenêtre glissante), même fonction que le
    # côté prédit (eval_dynmem_sequential.py), garantit un format texte identique
    # train/test (1er octobre). "" si pas de mémoire active (pas d'historique dispo).
    def _gt_longterm_stats_text(self, k):
        """serve_num (29/10) : derive de facon DETERMINISTE depuis les evenements GT eux-memes,
        meme etat incremental (pending/meme-score) que eval_tennis.predict_winners_from_spot
        en test, mais applique ici aux evenements GT (pas besoin de modele : le train a deja
        la verite terrain). serve_num=2 si le clip precedent de CE match etait "1 seul
        evenement serve+unforced-err" a serve_num=1 ET que le score n'a pas bouge depuis,
        sinon 1. Alimente update_stats_from_events -> double_faults/1stSrv%/split retour,
        cf. sa docstring."""
        if not self._mem_on or not self.use_lt:
            return ""
        player_stats = {}
        pending_single_fault = False
        prev_mp = None
        for hist_clip in self.mem_index.get(k, []):
            events = [frozenset(self.elem2idx[t] for t in parse_label(ev["label"]) if t in self.elem2idx)
                     for ev in hist_clip.get("events", [])]
            mp = hist_clip.get("meta_prompt") or {}
            serve_num = 2 if (pending_single_fault and prev_mp is not None and _same_score(prev_mp, mp)) else 1
            update_stats_from_events(player_stats, events,
                                     hist_clip.get("near_name"), hist_clip.get("far_name"),
                                     serve_num=serve_num)
            single_fault_event = (len(events) == 1 and SERVE_IDX in events[0] and UNFORCED_IDX in events[0])
            pending_single_fault = bool(single_fault_event and serve_num == 1)
            prev_mp = mp
        return build_long_term_stats_text_from_counts(player_stats) if player_stats else ""

    # ----- eval prefixes ----------------------------------------------------- #
    def eval_prefix_ids(self, k):
        """Retourne (pre_ids, post_ids). pre_ids=[] si REORDER_VISUAL est desactive ou si
        le marqueur visuel est absent du texte, l'appelant passe alors pre_ids_list=None
        ou une liste de tenseurs vides a model.spot_and_caption_batch, comportement
        EXACTEMENT inchange (cf. _encode_prefix_split)."""
        if self.fixed_prefix:
            return [], self.prefix_ids
        prefix = build_prefix(self.clips[k], k, self.text_mode, self.meta_fields,
                              self.mem_index, self.memory_turns,
                              stats_text=self._gt_longterm_stats_text(k))
        return self._encode_prefix_split(prefix)

    def eval_prefix_ids_dynmem(self, k, memory_caps):
        if not self._mem_on:
            return self.eval_prefix_ids(k)
        prefix = build_prefix_dynmem(self.clips[k], self.text_mode, self.meta_fields,
                                     memory_caps, self.memory_turns)
        return self._encode_prefix_split(prefix)

    # ----- text -------------------------------------------------------------- #
    def _build_text(self, clip, k):
        if self.qa_mode:
            # F3Set n'a pas de meta_prompt -> build_prefix() retombe sur le
            # générique "professionally commentate...". On construit donc le
            # prefix nous-mêmes : contexte minimal (noms des joueurs, qu'on a
            # bien dans le JSON F3Set) + la question tirée au sort.
            picked = sample_one_qa(clip)
            if picked is not None:
                q, a = picked
                near, far = clip.get("near_name"), clip.get("far_name")
                ctx = f"Players: {near} vs {far}. " if near and far else ""
                prefix = f"professionally commentate this tennis point. {ctx}Q: {q}\nA:"
                cap = " " + a
            else:
                prefix = build_prefix(clip, k, self.text_mode, self.meta_fields,
                                      self.mem_index, self.memory_turns)
                cap = ""
        else:
            prefix = build_prefix(clip, k, self.text_mode, self.meta_fields,
                                  self.mem_index, self.memory_turns,
                                  stats_text=self._gt_longterm_stats_text(k),
                                  pred_cache=getattr(self, "pred_cache", None),
                                  pred_ratio=getattr(self, "pred_ratio", 0.0))
            cap = clean_caption(clip.get("caption", ""))
        pre_ids = []
        if REORDER_VISUAL and VIS_MARKER in prefix:
            pre_ids, prefix_ids = self._encode_prefix_split(prefix)
        else:
            prefix_ids = self._encode_prefix(prefix)
        suf = self.tok.encode(cap, add_special_tokens=False)[: self.max_text - 1] + [self._eos]

        ids = prefix_ids + suf
        mask_ar = [0] * len(prefix_ids) + [1] * len(suf)
        loss_mask = [0] * len(prefix_ids) + [1] * len(suf)
        return ids, mask_ar, loss_mask, pre_ids

    # ----- item -------------------------------------------------------------- #
    def __getitem__(self, k):
        try:
            return self._get(k)
        except Exception as e:
            import random
            print(f"[dataset] skip '{self.clips[k]['video']}' ({type(e).__name__}: {e})")
            return self._get(random.randrange(len(self.clips)))

    def _get(self, k):
        clip = self.clips[k]
        n = int(clip["num_frames"])

        feat = torch.load(self._cache_path(clip["video"]), map_location="cpu", weights_only=True)
        if feat.dtype != torch.float16:
            feat = feat.to(torch.float16)

        base = np.asarray(sample_indices(n, self.stride, self.cache_maxf))
        base = base[: feat.shape[0]]
        feat = feat[: len(base)]

        if feat.shape[0] > self.max_frames:
            feat = feat[-self.max_frames:]
            base = base[-self.max_frames:]
        feat = feat.contiguous()
        idxs_arr = base
        T = feat.shape[0]
        assert T <= self.max_frames, (T, self.max_frames)

        coarse = np.zeros(T, np.int64)
        fine = np.zeros((T, self.C), np.float32)
        for ev in clip.get("events", []):
            p = int(np.argmin(np.abs(idxs_arr - ev["frame"])))
            hot = np.zeros(self.C, np.float32)
            for t in parse_label(ev["label"]):
                if t in self.elem2idx:
                    hot[self.elem2idx[t]] = 1.0
            for d in range(-self.dilate_len, self.dilate_len + 1):
                q = p + d
                if 0 <= q < T:
                    coarse[q] = 1
                    fine[q] = np.maximum(fine[q], hot)

        ids, mask_ar, loss_mask, pre_ids = self._build_text(clip, k)

        # RoPE temporel réel (29/09, cf. pretrain_e2e.py/WindowQADataset) : idxs_arr est l'indice
        # de frame NATIF (donc reflète déjà les trous d'un sous-échantillonnage linspace pour les
        # clips longs > cache_maxf), ramené à "frames à REF_FPS équivalent" pour que 2 clips à fps
        # différent codent le même temps réel par la même position RoPE. Toujours calculé (coût
        # négligeable) ; son USAGE est optionnel côté appelant (model.forward()/spot_batch(...)
        # n'en tiennent compte que si on leur passe explicitement vis_time_pos).
        fps = float(clip.get("fps") or REF_FPS)
        vis_time_pos = torch.from_numpy((idxs_arr - idxs_arr[0]).astype(np.float32)) * (REF_FPS / fps) \
            if T > 0 else torch.zeros(0, dtype=torch.float32)

        item = {
            "feature": feat,
            "coarse_label": torch.from_numpy(coarse),
            "fine_label": torch.from_numpy(fine),
            "text_ids": torch.tensor(ids, dtype=torch.long),
            "mask_ar": torch.tensor(mask_ar, dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
            "video": clip["video"],
            "num_frames": n,
            "vis_time_pos": vis_time_pos,
            "kept_idxs": torch.tensor(idxs_arr, dtype=torch.long),
            "mem_segments": self._get_mem_segments(k),
            "pre_ids": torch.tensor(pre_ids, dtype=torch.long),
        }
        aud = self._audio_tokens(clip, idxs_arr)          # (23/10) None sauf adaptateur audio actif
        if aud is not None:
            item["audio_feat"], item["audio_pos"] = aud
        return item


def collate_fn(batch):
    """Collate function supporting batch_size >= 1 with padding for variable T and L."""
    if len(batch) == 1:
        return batch[0]

    max_T = max(item["feature"].shape[0] for item in batch)
    max_L = max(item["text_ids"].shape[0] for item in batch)
    C = batch[0]["fine_label"].shape[1]
    batch_size = len(batch)

    features = torch.zeros(batch_size, max_T, batch[0]["feature"].shape[1], dtype=batch[0]["feature"].dtype)
    coarse_labels = torch.zeros(batch_size, max_T, dtype=torch.long)
    fine_labels = torch.zeros(batch_size, max_T, C, dtype=torch.float32)
    
    text_ids = torch.zeros(batch_size, max_L, dtype=torch.long)
    mask_ar = torch.zeros(batch_size, max_L, dtype=torch.long)
    loss_mask = torch.zeros(batch_size, max_L, dtype=torch.long)
    
    videos = []
    num_frames_list = []
    kept_idxs_list = []

    for i, item in enumerate(batch):
        T = item["feature"].shape[0]
        L = item["text_ids"].shape[0]

        features[i, :T] = item["feature"]
        coarse_labels[i, :T] = item["coarse_label"]
        fine_labels[i, :T] = item["fine_label"]

        text_ids[i, :L] = item["text_ids"]
        mask_ar[i, :L] = item["mask_ar"]
        loss_mask[i, :L] = item["loss_mask"]

        videos.append(item["video"])
        num_frames_list.append(item["num_frames"])
        kept_idxs_list.append(item["kept_idxs"])

    return {
        "feature": features,
        "coarse_label": coarse_labels,
        "fine_label": fine_labels,
        "text_ids": text_ids,
        "mask_ar": mask_ar,
        "loss_mask": loss_mask,
        "video": videos,
        "num_frames": num_frames_list,
        "kept_idxs": kept_idxs_list,
    }