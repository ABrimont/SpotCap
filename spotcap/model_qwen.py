import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training

from spotcap.group_heads import GroupHeads, group_loss, validate_groups
from spotcap.bidir_attn import prefix_attention_dict, prefix_attention_dict_multi


def infer_proj_from_ckpt(path):
    """(15 oct) Lit l'adaptateur visuel réellement sauvé dans <path>/custom_heads.pt.
    Retourne (proj_kind, vis_dim) : ("mlp", in_features) si proj_visual a des poids, ("identity", None)
    s'il est vide, (None, None) si pas de checkpoint. Indispensable car proj="auto" choisit "identity"
    dès que vis_dim == 2560, alors que pretrain_qa100_pool2560_len256 a été entraîné avec --proj mlp
    (-> load_state_dict planterait, ou chaîne zero-shot/curriculum/éval incohérente)."""
    f = os.path.join(path, "custom_heads.pt") if path else None
    if not f or not os.path.isfile(f):
        return None, None
    sd = torch.load(f, map_location="cpu")["proj_visual"]
    if not sd:
        return "identity", None
    return "mlp", int(sd["0.weight"].shape[1])


def resolve_proj(proj, vis_dim, ckpt_path, who=""):
    """proj='auto' + checkpoint fourni -> adaptateur ET vis_dim du checkpoint (prioritaires)."""
    kind, vd = infer_proj_from_ckpt(ckpt_path)
    if proj != "auto" or kind is None:
        return proj, vis_dim
    if vd is not None and vd != vis_dim:
        print(f"[{who}] ATTENTION vis_dim={vis_dim} demandé mais le checkpoint {ckpt_path} a un MLP {vd}->H : vis_dim={vd} utilisé", flush=True)
        vis_dim = vd
    print(f"[{who}] adaptateur déduit du checkpoint {ckpt_path} : proj={kind} vis_dim={vis_dim}", flush=True)
    return kind, vis_dim


class AudioAdapter(nn.Module):
    """(23/10, adaptateur audio) proj_audio : feature audio d'UN service (embedding d'un classifieur
    audio de faute externe, non inclus dans cette release, 129 =
    128 activations poolees du CNN + logit de faute) -> UN token dans l'espace d'embedding du LLM.
    Standardisation (mu/sd, buffers fixes depuis le cache d'entrainement) -> MLP 129->512->H -> LayerNorm(H)
    dont le gain est initialise a la RMS des tokens visuels (set_out_rms) pour entrer dans le flux residuel
    a la meme echelle. ~1.4M parametres : la SEULE chose entrainee par scripts/train/train_audio_adapter.py."""
    def __init__(self, d_in, hidden_dim, d_mid=512):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.net = nn.Sequential(nn.Linear(d_in, d_mid), nn.GELU(), nn.Linear(d_mid, hidden_dim),
                                 nn.LayerNorm(hidden_dim))

    @torch.no_grad()
    def set_out_rms(self, rms):
        self.net[-1].weight.fill_(float(rms))
        self.net[-1].bias.zero_()

    def forward(self, x):
        return self.net((x.float() - self.mu) / self.sd)


class _GatedMLPProj(nn.Module):
    """proj_visual = Linear->GELU->LayerNorm->Linear enveloppe dans un residu a gate scalaire
    ZERO-INIT (31/10) : forward(x) = x + gate*mlp(x). gate=0 a l'init -> sortie IDENTIQUE a
    proj=identity au premier pas (aucune perturbation du token visuel au demarrage), le MLP
    apprend ensuite a devier progressivement de ce point de depart stable. Cf. docstring du
    site d'appel (proj="mlp_gated") pour le parallele avec MMFuserV2."""
    def __init__(self, dim, mlp_ratio=1):
        super().__init__()
        hidden = dim * mlp_ratio
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.LayerNorm(hidden), nn.Linear(hidden, dim))
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gate * self.mlp(x)


class UnifiedTennisModel(nn.Module):
    def __init__(
        self,
        qwen_name="Qwen/Qwen3-4B-Base",
        vis_dim=1024,
        n_classes=29,
        lora_r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        fg_weight=5.0,
        lam_group=1.0,
        lam_cap=1.0,
        group_reduce="mean",
        proj="auto",
        audio_dim=0,
        qlora=False,
        group_axis_weights=None,
        bidir=True,
    ):
        """bidir (6/11, ablation) : True (defaut, inchange) -> masque 4D prefix-LM
        construit a la main (bidir_attn.py), le bloc visuel se voit dans les deux
        sens. False -> ce masque 4D personnalise n'est JAMAIS construit ; on passe
        a la place le masque de padding standard 2D a self.qwen(...), qui retombe
        alors sur son propre masquage causal interne (comportement par defaut
        AutoModelForCausalLM, frame i ne voit que 0..i comme le reste du texte).
        attn_implementation reste "eager" dans tous les cas (simplicite, cf. ticket).
        """
        """qlora (25/10) : False (defaut, inchange) -> base_model charge en bf16 comme avant. True ->
        base_model charge quantise en 4-bit (bitsandbytes nf4, double quant, compute en bf16) via
        BitsAndBytesConfig, puis prepare_model_for_kbit_training (cast des normes en fp32, active
        les gradients d'entree (requis pour que le gradient checkpointing fonctionne sur un modele
        gele en 4-bit) AVANT d'attacher les adaptateurs LoRA. Objectif : liberer de la VRAM sur les
        poids geles du LLM (4-bit au lieu de bf16) pour absorber des composants plus gros ailleurs
        (pool_extra_layers, batch, etc.) au meme budget GPU, pas un gain de qualite en soi, la
        quantization introduit un peu de bruit numerique sur la base (les poids LoRA, eux, restent
        bf16 pleine precision, seul le forward de la base passe par bnb).
        audio_dim (23/10) : >0 -> cree proj_audio (AudioAdapter) ; les tokens audio (un par service,
        batch["audio_feat"] (n,audio_dim) + batch["audio_pos"] (n,) = index de frame du service) sont
        inseres A LA FIN du bloc visuel (donc dans le bloc bidirectionnel, position RoPE = celle de la frame
        du service), les tetes de spotting lisent toujours les T frames seules. 0 (defaut) = inchange."""
        """proj : adaptateur visuel -> espace d'embedding du LLM.
             "mlp"      : 2 couches (vis_dim -> H -> H), historique (AttnPool 2048 -> MLP -> Qwen)
             "identity" : aucune projection ; exige vis_dim == hidden_size (l'AttnPool de l'encodeur
                          sort DIRECTEMENT au format du LLM, cf. SpotCap_GT, pool_dim 2560)
             "auto"     : identity si vis_dim == hidden_size, mlp sinon"""
        super().__init__()
        validate_groups(n_classes)          # fail loudly if vocab order != group constants
        self.bidir = bidir
        self.fg_weight = fg_weight
        self.lam_group = lam_group
        self.lam_cap = lam_cap
        self.group_reduce = group_reduce    # "mean" (défaut, historique) ou "sum" (28/09)
        self.group_axis_weights = group_axis_weights   # (31/10) None = inchange, cf. group_heads.group_loss

        self.tok = AutoTokenizer.from_pretrained(qwen_name)
        # Base models (esp. Qwen3-*-Base) often ship WITHOUT a pad token. The whole
        # model relies on tok.pad_token_id for attention masks / padding, so set it.
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        # attn_implementation="eager", REQUIS par bidir_attn.py : on fournit un
        # masque 4D précalculé "à la main" (biais additif flottant), format que
        # seule l'implémentation eager consomme directement. torch==2.5.1 ici ne
        # supporte pas le mécanisme officiel or_mask_function (vmap, besoin
        # torch>=2.6) sinon on aurait pu rester sur sdpa. Cf. bidir_attn.py.
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ) if qlora else None
        base_model = AutoModelForCausalLM.from_pretrained(
            qwen_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation="eager",
            quantization_config=bnb_config,
        )
        if qlora:
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)
            print(f"[model] base LLM chargee en 4-bit (QLoRA, nf4, compute bf16)", flush=True)

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]
        )
        self.qwen = get_peft_model(base_model, peft_config)
        hidden_dim = self.qwen.config.hidden_size

        if proj == "auto":
            proj = "identity" if vis_dim == hidden_dim else "mlp"
        if proj == "identity":
            assert vis_dim == hidden_dim, f"proj=identity exige vis_dim ({vis_dim}) == hidden_size ({hidden_dim})"
            self.proj_visual = nn.Identity()      # tokens visuels injectés tels quels dans le LLM
        elif proj == "mlp":
            self.proj_visual = nn.Sequential(
                nn.Linear(vis_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim)
            )
        elif proj == "mlp_gated":
            # (31/10) out = x + gate*mlp(x), gate scalaire ZERO-INIT -> sortie = x EXACTEMENT au
            # premier pas (comme identity), le MLP devie ensuite progressivement, meme logique
            # de stabilite que mmfuse_MAJ/mmfuser_module_v2.py::MMFuserV2 (gate_attn/gate_mlp
            # zero-init). Exige vis_dim == hidden_dim (comme identity) pour que le residu ait un sens.
            assert vis_dim == hidden_dim, f"proj=mlp_gated exige vis_dim ({vis_dim}) == hidden_size ({hidden_dim})"
            self.proj_visual = _GatedMLPProj(hidden_dim)
        else:
            raise ValueError(f"proj inconnu : {proj}")
        self.proj_kind = proj
        print(f"[model] adaptateur visuel : {proj} (vis_dim={vis_dim}, hidden={hidden_dim})", flush=True)
        self.proj_audio = AudioAdapter(audio_dim, hidden_dim) if audio_dim > 0 else None
        if self.proj_audio is not None:
            print(f"[model] adaptateur audio : {audio_dim} -> {hidden_dim} "
                  f"({sum(p.numel() for p in self.proj_audio.parameters())/1e6:.2f}M params)", flush=True)

        self.coarse_head = nn.Linear(hidden_dim, 2)
        self.group_heads = GroupHeads(hidden_dim)      # 8 per-axis heads (argmax at decode)

        self.ce_cap = nn.CrossEntropyLoss(ignore_index=-100)

    # ----------------------------------------------------------------- #
    @property
    def embed(self):
        """Accès sécurisé et universel aux embeddings d'entrée peu importe la version de transformers."""
        base_model = self.qwen.get_base_model()
        if hasattr(base_model, "get_input_embeddings"):
            return base_model.get_input_embeddings()
        return base_model.model.embed_tokens

    def gc_enable(self):
        if hasattr(self.qwen, "gradient_checkpointing_enable"):
            self.qwen.gradient_checkpointing_enable()

    def gc_disable(self):
        if hasattr(self.qwen, "gradient_checkpointing_disable"):
            try:
                self.qwen.gradient_checkpointing_disable()
            except Exception:
                pass

    def _coarse_loss(self, coarse_logits, coarse_label, valid_mask):
        w = torch.tensor([1.0, float(self.fg_weight)], device=coarse_logits.device)
        c = F.cross_entropy(coarse_logits.reshape(-1, 2), coarse_label.reshape(-1),
                            weight=w, reduction="none")
        return (c * valid_mask.reshape(-1).float()).sum() / valid_mask.sum().clamp_min(1.0)

    # ----------------------------------------------------------------- #
    # shared helper: build a left/right-padded [visual | prompt] batch.
    # returns inp (B,Lmax,H) embeds, att (B,Lmax) mask, Ts (visual lens), Ls (total lens)
    # ----------------------------------------------------------------- #
    def _audio_tokens(self, audio, device):
        """audio : None ou (feat (n,d), pos (n,)) -> (1,n,H) embeddings audio (ou None si vide / pas d'adaptateur)."""
        if audio is None or self.proj_audio is None:
            return None
        feat = audio[0]
        if feat is None or feat.numel() == 0:
            return None
        if feat.dim() == 1:
            feat = feat.unsqueeze(0)
        return self.proj_audio(feat.to(device, non_blocking=True)).to(self.embed.weight.dtype).unsqueeze(0)

    def _pack_visual_prompt(self, feats, prefix_ids_list, device, left_pad, pre_ids_list=None, audio_list=None, pad_to=None):
        """pre_ids_list (optionnel, REORDER_VISUAL 7 oct) : liste de B tenseurs 1D de
        tokens a placer AVANT le bloc visuel (sinon vis_start=0 comme avant). Retourne
        Lpres (longueur du pre-texte par sample, 0 partout si pre_ids_list est None) en
        plus de Ts/Ls, pour que l'appelant calcule vis_start = (Lmax-L)+Lpre (left_pad).
        audio_list (optionnel, 23/10) : liste de B entrees None ou (feat (n,d), pos (n,)) -> n tokens
        audio inseres juste APRES les T frames (dans le bloc bidirectionnel) ; Tas = n par sample
        (0 partout si audio_list est None -> comportement inchange)."""
        B = len(feats)
        embdt = self.embed.weight.dtype
        seqs, Ts, Ls, Lpres, Tas = [], [], [], [], []
        for i, (feat, pid) in enumerate(zip(feats, prefix_ids_list)):
            if feat.dim() == 2:
                feat = feat.unsqueeze(0)
            if pid.dim() == 1:
                pid = pid.unsqueeze(0)
            feat = feat.to(device, non_blocking=True)
            pid = pid.to(device, non_blocking=True)
            vis = self.proj_visual(feat.float()).to(embdt)      # (1, T, H)
            aud = self._audio_tokens(audio_list[i] if audio_list is not None else None, device)
            Ta = 0
            if aud is not None:
                Ta = aud.shape[1]
                vis = torch.cat([vis, aud], dim=1)             # (1, T+Ta, H), audio en fin de bloc visuel
            txt = self.embed(pid)                              # (1, L, H)
            pre_ids = pre_ids_list[i] if pre_ids_list is not None else None
            if pre_ids is not None and pre_ids.numel() > 0:
                if pre_ids.dim() == 1:
                    pre_ids = pre_ids.unsqueeze(0)
                pre = self.embed(pre_ids.to(device, non_blocking=True))  # (1, Lpre, H)
                seq = torch.cat([pre, vis, txt], dim=1)[0]
                Lpres.append(pre.shape[1])
            else:
                seq = torch.cat([vis, txt], dim=1)[0]              # (T+L, H)
                Lpres.append(0)
            seqs.append(seq); Ts.append(vis.shape[1] - Ta); Ls.append(seq.shape[0]); Tas.append(Ta)

        Lmax = max(max(Ls), pad_to) if pad_to else max(Ls)
        H = seqs[0].shape[-1]
        inp = torch.zeros(B, Lmax, H, dtype=embdt, device=device)
        att = torch.zeros(B, Lmax, dtype=torch.long, device=device)
        for i, (seq, L) in enumerate(zip(seqs, Ls)):
            if left_pad:
                inp[i, Lmax - L:] = seq
                att[i, Lmax - L:] = 1
            else:
                inp[i, :L] = seq
                att[i, :L] = 1
        return inp, att, Ts, Ls, Lpres, Tas

    # ----------------------------------------------------------------- #
    # Mémoire LONGUE façon TennisExpert (1er octobre) : S_t = {(V_i,M_i,C_i)},
    # plusieurs blocs [visuel|texte] concaténés dans UNE séquence (un par
    # point mémorisé + le point courant en dernier), chaque bloc visuel
    # bidirectionnel EN SON SEIN SEULEMENT (cf. bidir_attn.build_prefix_mask_multi).
    # Chemin de code séparé de _pack_visual_prompt/forward existants (jamais
    # appelé si mem_segments est vide), n'affecte aucun run en cours.
    # ----------------------------------------------------------------- #
    def _pack_multi(self, segments_list, device, left_pad):
        """segments_list : liste (len B) de listes de segments ordonnées
        [mem_le_plus_ancien, ..., mem_le_plus_récent, COURANT], chaque segment
        {"feat": (T,vis_dim) fp16, "vis_time_pos": (T,) optionnel, "text_ids": (L,)}.
        Le DERNIER segment de chaque liste est le point courant, son bloc
        visuel est celui que lisent coarse_head/group_heads.
        Positions RoPE : monotones croissantes à travers toute la séquence
        (chaque segment reprend juste après le max du précédent) -> un point
        mémorisé plus ancien a des positions plus petites, donc une distance
        RoPE relative plus grande au point courant, encode naturellement la
        "fraîcheur" de chaque souvenir.
        Retourne inp (B,Lmax,H), att (B,Lmax), seg_ids (B,Lmax) [-1=texte,
        sinon id de bloc croissant par segment (cf. prefix_attention_dict_multi)],
        pos (B,Lmax) float, cur_vis_range (liste de (start,end) absolus, après
        padding, du bloc visuel du point COURANT pour chaque sample)."""
        B = len(segments_list)
        embdt = self.embed.weight.dtype
        seqs, seg_id_seqs, pos_seqs, Ls = [], [], [], []
        cur_vis_rel_range = []

        for segs in segments_list:
            pieces, seg_id_pieces, pos_pieces = [], [], []
            cursor = 0.0
            running_len = 0
            n_segs = len(segs)
            for i, seg in enumerate(segs):
                feat = seg["feat"].to(device, non_blocking=True)
                if feat.dim() == 2:
                    feat = feat.unsqueeze(0)
                vis = self.proj_visual(feat.float()).to(embdt)[0]      # (T,H)
                T = vis.shape[0]
                vtp = seg.get("vis_time_pos", None)
                vtp = vtp.to(device).float() if vtp is not None else \
                    torch.arange(T, device=device, dtype=torch.float32)
                seg_pos = cursor + vtp
                pieces.append(vis)
                seg_id_pieces.append(torch.full((T,), i, device=device, dtype=torch.long))
                pos_pieces.append(seg_pos)
                if i == n_segs - 1:
                    cur_vis_rel_range.append((running_len, running_len + T))
                running_len += T
                cursor = (float(seg_pos.max().item()) + 1.0) if T > 0 else cursor

                pid = seg["text_ids"].to(device, non_blocking=True)
                if pid.dim() == 1:
                    pid = pid.unsqueeze(0)
                txt = self.embed(pid)[0]                                # (L,H)
                L = txt.shape[0]
                txt_pos = cursor + torch.arange(L, device=device, dtype=torch.float32)
                pieces.append(txt)
                seg_id_pieces.append(torch.full((L,), -1, device=device, dtype=torch.long))
                pos_pieces.append(txt_pos)
                running_len += L
                cursor = (float(txt_pos.max().item()) + 1.0) if L > 0 else cursor

            seqs.append(torch.cat(pieces, dim=0))
            seg_id_seqs.append(torch.cat(seg_id_pieces, dim=0))
            pos_seqs.append(torch.cat(pos_pieces, dim=0))
            Ls.append(running_len)

        Lmax = max(Ls)
        H = seqs[0].shape[-1]
        inp = torch.zeros(B, Lmax, H, dtype=embdt, device=device)
        att = torch.zeros(B, Lmax, dtype=torch.long, device=device)
        seg_ids_b = torch.full((B, Lmax), -1, dtype=torch.long, device=device)
        pos_b = torch.zeros(B, Lmax, dtype=torch.float32, device=device)
        cur_vis_abs_range = []
        for i, L in enumerate(Ls):
            off = (Lmax - L) if left_pad else 0
            inp[i, off:off + L] = seqs[i]
            att[i, off:off + L] = 1
            seg_ids_b[i, off:off + L] = seg_id_seqs[i]
            pos_b[i, off:off + L] = pos_seqs[i]
            rs, re = cur_vis_rel_range[i]
            cur_vis_abs_range.append((rs + off, re + off))
        return inp, att, seg_ids_b, pos_b, cur_vis_abs_range

    def forward_multi(self, batch_list, device, spot_on=True, cap_on=True):
        """Variante de forward() pour la mémoire longue. batch_list : liste
        (len B) d'items _get() (chacun avec sa propre liste 'mem_segments' +
        son feature/vis_time_pos/text_ids/loss_mask/coarse_label/fine_label
        propres). Construit pour chaque sample [mem_segments... , COURANT]
        puis calcule les pertes de spotting SUR LE SEUL bloc visuel courant
        (coarse_label/fine_label sont alignés sur ce bloc, pas sur la mémoire)
        et la perte de captioning sur le texte du dernier segment uniquement
        (loss_mask des segments mémoire est nul par construction : score+
        légende réelle, jamais une cible de loss)."""
        B = len(batch_list)
        segments_list = []
        for item in batch_list:
            segs = list(item.get("mem_segments", []))
            segs = segs + [{"feat": item["feature"], "vis_time_pos": item.get("vis_time_pos"),
                           "text_ids": item["text_ids"]}]
            segments_list.append(segs)

        inp, att, seg_ids, pos, cur_vis_range = self._pack_multi(segments_list, device, left_pad=False)
        if self.bidir:
            prefix_mask = prefix_attention_dict_multi(inp.shape[1], seg_ids, att, dtype=inp.dtype, device=device)
        else:
            prefix_mask = att
        out = self.qwen(inputs_embeds=inp, attention_mask=prefix_mask,
                        position_ids=pos, output_hidden_states=True)
        h = out.hidden_states[-1]

        zero = h.sum() * 0.0
        total = zero
        loss_coarse_acc = loss_group_acc = loss_cap_acc = zero
        n_spot = n_cap = 0

        for i, item in enumerate(batch_list):
            rs, re = cur_vis_range[i]
            vis_h_i = h[i, rs:re].unsqueeze(0).float()                  # (1,T,H)
            T = vis_h_i.shape[1]
            coarse_label = item["coarse_label"].to(device).unsqueeze(0)[:, :T]
            fine_label = item["fine_label"].to(device).unsqueeze(0)[:, :T]
            vis_mask_i = torch.ones(1, T, device=device, dtype=torch.long)

            if spot_on:
                coarse_logits = self.coarse_head(vis_h_i)
                group_logits = self.group_heads(vis_h_i)
                loss_coarse_acc = loss_coarse_acc + self._coarse_loss(coarse_logits, coarse_label, vis_mask_i)
                event_mask = (coarse_label == 1) & (vis_mask_i == 1)
                loss_group_acc = loss_group_acc + group_loss(group_logits, fine_label.float(),
                                                             event_mask.long(), reduce=self.group_reduce,
                                                             axis_weights=self.group_axis_weights)
                n_spot += 1

            if cap_on:
                off = re  # le texte du segment courant suit immédiatement son bloc visuel
                L = item["text_ids"].shape[0]
                txt_h_i = h[i, off:off + L].unsqueeze(0).to(self.embed.weight.dtype)
                shift_logits = self.qwen.lm_head(txt_h_i)[:, :-1, :].contiguous()
                shift_labels = item["text_ids"].to(device)[1:].contiguous().long().unsqueeze(0)
                cap_keep = item["loss_mask"].to(device)[1:].contiguous().bool().unsqueeze(0)
                shift_labels = shift_labels.masked_fill(~cap_keep, -100)
                loss_cap_acc = loss_cap_acc + self.ce_cap(
                    shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
                n_cap += 1

        loss_coarse = loss_coarse_acc / max(1, n_spot)
        loss_group = loss_group_acc / max(1, n_spot)
        loss_cap = loss_cap_acc / max(1, n_cap)
        if spot_on:
            total = total + loss_coarse + self.lam_group * loss_group
        if cap_on:
            total = total + self.lam_cap * loss_cap

        return {"loss": total, "coarse": float(loss_coarse), "group": float(loss_group),
                "cap": float(loss_cap)}

    # ----------------------------------------------------------------- #
    def forward(self, batch, device, spot_on=True, cap_on=True):
        if isinstance(batch, list):
            batch = batch[0]

        feat = batch["feature"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        loss_mask = batch["loss_mask"].to(device, non_blocking=True)
        coarse_label = batch["coarse_label"].to(device, non_blocking=True)
        fine_label = batch["fine_label"].to(device, non_blocking=True)

        # Tokens audio (23/10, adaptateur audio) : batch["audio_feat"] (n,d) + batch["audio_pos"] (n,) ->
        # n tokens inseres en fin de bloc visuel (B=1 seulement). Absent / proj_audio=None -> Ta=0, inchange.
        aud = None
        Ta = 0
        if self.proj_audio is not None and batch.get("audio_feat", None) is not None and batch["audio_feat"].numel() > 0:
            aud = self._audio_tokens((batch["audio_feat"], batch["audio_pos"]), device)    # (1, Ta, H)
            Ta = aud.shape[1]

        if feat.dim() == 2:
            feat = feat.unsqueeze(0)
        if text_ids.dim() == 1:
            text_ids = text_ids.unsqueeze(0)
            loss_mask = loss_mask.unsqueeze(0)
        if coarse_label.dim() == 1:
            coarse_label = coarse_label.unsqueeze(0)
        if fine_label.dim() == 2:
            fine_label = fine_label.unsqueeze(0)

        B, T_max, _ = feat.shape
        assert Ta == 0 or B == 1, "tokens audio : batch de taille 1 seulement (chemin d'entrainement de l'adaptateur)"

        # visual length mask (padded frames -> 0)
        raw_idxs = batch.get("kept_idxs", None)
        lens = [T_max] * B
        if raw_idxs is not None:
            if isinstance(raw_idxs, torch.Tensor):
                lens = [raw_idxs.numel() if raw_idxs.dim() > 0 else 1] * B
            elif isinstance(raw_idxs, (list, tuple)):
                lens = []
                for it in raw_idxs:
                    if isinstance(it, torch.Tensor):
                        lens.append(it.numel() if it.dim() > 0 else 1)
                    elif hasattr(it, "__len__"):
                        lens.append(len(it))
                    else:
                        lens.append(T_max)
        lens_t = torch.tensor(lens, device=device, dtype=torch.long)
        vis_mask = (torch.arange(T_max, device=device).unsqueeze(0) < lens_t.unsqueeze(1)).long()
        txt_mask = (text_ids != self.tok.pad_token_id).long()

        # REORDER_VISUAL (7 oct) : batch["pre_ids"] optionnel, texte PLACE AVANT le
        # bloc visuel (ex. L_t + S_t), au lieu du bloc visuel toujours en position 0.
        # Vide (Lpre=0, cas par defaut) -> comportement EXACTEMENT inchange.
        pre_ids = batch.get("pre_ids", None)
        if pre_ids is not None:
            pre_ids = pre_ids.to(device, non_blocking=True)
            if pre_ids.dim() == 1:
                pre_ids = pre_ids.unsqueeze(0)
        Lpre = pre_ids.shape[-1] if pre_ids is not None else 0
        aud_mask = torch.ones(B, Ta, device=device, dtype=torch.long)      # (B, 0) sans audio -> cat neutre
        if Lpre > 0:
            pre_mask = (pre_ids != self.tok.pad_token_id).long()
            attention_mask = torch.cat([pre_mask, vis_mask, aud_mask, txt_mask], dim=1)
        else:
            attention_mask = torch.cat([vis_mask, aud_mask, txt_mask], dim=1)

        # RIGHT-padded batch has a mask gap (padded frames sit between each clip's
        # real visual et son texte). Derive position_ids from the mask so the text
        # block keeps positions T_i.. (no gap) -> batched training is positionally
        # identical to batch_size=1. At B=1 this equals arange (no change).
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)

        # ---- RoPE temporel réel sur le bloc visuel (28/09) ---------------------- #
        # Par défaut, position_ids ci-dessus ne compte QUE le rang (0,1,2...) des
        # frames gardées : deux frames voisines sont vues comme équidistantes,
        # quel que soit le vrai temps écoulé (fps différent d'un clip à l'autre,
        # ou frames sautées par un sous-échantillonnage). RoPE (Qwen3RotaryEmbedding
        # .forward) caste position_ids en float et l'utilise directement dans les
        # fréquences, accepte donc nativement des positions RÉELLES, pas
        # seulement des rangs entiers (vérifié 28/09).
        # batch["vis_time_pos"] (optionnel) : position réelle de chaque frame du
        # bloc visuel, en "frames à FPS_REF équivalent" (cf. pretrain_e2e.py, calculé
        # depuis kept_idxs et le fps du clip). Si absent -> comportement inchangé.
        vis_time_pos = batch.get("vis_time_pos", None)
        if vis_time_pos is not None:
            vis_time_pos = vis_time_pos.to(device, non_blocking=True).float()
            if vis_time_pos.dim() == 1:
                vis_time_pos = vis_time_pos.unsqueeze(0)
            position_ids = position_ids.float()
            # +Lpre partout (bug 9 oct) : vis_time_pos est relatif (demarre a 0), sans
            # decalage la position RECULE au lieu de continuer apres le pre-texte quand
            # REORDER_VISUAL+temporal_rope sont actifs ensemble.
            position_ids[:, Lpre:Lpre + T_max] = Lpre + vis_time_pos
            if Ta > 0:   # tokens audio : position RoPE de LA FRAME du service (meme instant), cf. _audio_rope_pos
                apos = batch["audio_pos"].to(device).long().clamp(0, T_max - 1)
                position_ids[:, Lpre + T_max:Lpre + T_max + Ta] = Lpre + vis_time_pos[0, apos]
            # le texte reprend juste après le max de position visuelle RÉELLE de
            # chaque sample (au lieu de T_max) -> pas de saut ni de chevauchement
            # avec les positions temporelles du bloc visuel.
            vis_pos_masked = vis_time_pos.masked_fill(vis_mask == 0, float("-inf"))
            txt_start = Lpre + torch.ceil(vis_pos_masked.amax(dim=1, keepdim=True).clamp_min(0.0)) + 1.0
            txt_rank = (txt_mask.float().cumsum(-1) - 1.0).clamp_min(0.0)
            position_ids[:, Lpre + T_max + Ta:] = txt_start + txt_rank

        vis = self.proj_visual(feat.float()).to(self.embed.weight.dtype)
        if Ta > 0:
            vis = torch.cat([vis, aud], dim=1)          # (1, T_max+Ta, H), audio en fin de bloc visuel
        txt = self.embed(text_ids)
        if Lpre > 0:
            pre = self.embed(pre_ids)
            seq = torch.cat([pre, vis, txt], dim=1)
        else:
            seq = torch.cat([vis, txt], dim=1)
        seq_len = seq.shape[1]

        # Bloc visuel = positions [Lpre, Lpre+T_max+Ta) pour TOUS les samples (Lpre=0, Ta=0
        # par defaut -> inchange). -> bidirectionnel sur tout le bloc (cf.
        # bidir_attn.py) ; le reste (padding interne 0..T_max
        # au-delà de vis_mask) est de toute façon exclu par attention_mask.
        vis_start = torch.full((B,), Lpre, device=device, dtype=torch.long)
        vis_end = torch.full((B,), Lpre + T_max + Ta, device=device, dtype=torch.long)
        if self.bidir:
            prefix_mask = prefix_attention_dict(seq_len, vis_start, vis_end, attention_mask,
                                                dtype=seq.dtype, device=device)
        else:
            prefix_mask = attention_mask

        out = self.qwen(inputs_embeds=seq, attention_mask=prefix_mask,
                        position_ids=position_ids, output_hidden_states=True)
        h = out.hidden_states[-1]

        vis_h = h[:, Lpre:Lpre + T_max].float()          # les tetes de spot lisent les T frames seules (pas l'audio)
        txt_h = h[:, Lpre + T_max + Ta:].to(self.embed.weight.dtype)

        zero = vis_h.sum() * 0.0
        total = zero
        loss_coarse = loss_group = torch.zeros((), device=device)

        if spot_on:
            coarse_logits = self.coarse_head(vis_h)           # (B, T, 2)
            group_logits = self.group_heads(vis_h)             # dict of (B, T, ·)
            loss_coarse = self._coarse_loss(coarse_logits, coarse_label, vis_mask)
            event_mask = (coarse_label == 1) & (vis_mask == 1)
            loss_group = group_loss(group_logits, fine_label.float(), event_mask.long(),
                                    reduce=self.group_reduce, axis_weights=self.group_axis_weights)
            total = total + loss_coarse + self.lam_group * loss_group

        loss_cap = torch.zeros((), device=device)
        if cap_on:
            shift_logits = self.qwen.lm_head(txt_h)[:, :-1, :].contiguous()
            shift_labels = text_ids[:, 1:].contiguous().long()
            cap_keep = loss_mask[:, 1:].contiguous().bool()
            shift_labels = shift_labels.masked_fill(~cap_keep, -100)
            loss_cap = self.ce_cap(shift_logits.reshape(-1, shift_logits.shape[-1]),
                                   shift_labels.reshape(-1))
            total = total + self.lam_cap * loss_cap

        return {"loss": total,
                "coarse": float(loss_coarse), "group": float(loss_group),
                "cap": float(loss_cap)}

    # ----------------------------------------------------------------- #
    # BATCHED spotting only (no generation). Cheap -> used for shots-only eval.
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def _audio_rope_pos(self, pos, i, s, T, Ta, Lp, vtp, audio_list):
        """(23/10) positions RoPE des Ta tokens audio du sample i (places en [s+T, s+T+Ta)) = Lp + vtp[frame du
        service], "au meme instant" que la frame visuelle du service (pas une position de rang)."""
        if Ta > 0 and audio_list is not None and audio_list[i] is not None:
            apos = audio_list[i][1].to(device=pos.device).long().clamp(0, max(0, T - 1))
            pos[i, s + T:s + T + Ta] = Lp + vtp[apos]

    def spot_batch(self, feats, prefix_ids_list, device, vis_time_pos_list=None, pre_ids_list=None,
                   return_hidden=False, audio_list=None):
        """Returns a list (len B) of (coarse_logits (T,2), group_logits dict (T,·)).
        return_hidden=True (23/10, tete winner R2b) : ajoute vis_h (T,H) float32 en 3e element
        (etats caches de la derniere couche sur le bloc visuel, ceux que lisent les tetes de spot).
        vis_time_pos_list (optionnel, 29/09) : liste de B tenseurs 1D (position RoPE réelle de
        chaque frame, cf. WindowQADataset.vis_time_pos), pour être cohérent avec un modèle
        entraîné avec RoPE temporel (sinon l'éval retombe sur le rang séquentiel, MISMATCH avec
        l'entraînement si celui-ci utilisait déjà des positions réelles).
        audio_list (optionnel, 23/10) : cf. _pack_visual_prompt, tokens audio en fin de bloc visuel
        (bidirectionnel avec les frames), les tetes lisent toujours les T frames seules."""
        self.eval()
        inp, att, Ts, Ls, Lpres, Tas = self._pack_visual_prompt(feats, prefix_ids_list, device,
                                                                left_pad=True, pre_ids_list=pre_ids_list,
                                                                audio_list=audio_list)
        pos = (att.long().cumsum(-1) - 1).clamp_min(0)
        Lmax = inp.shape[1]
        # LEFT padding -> vis block for sample i sits at [Lmax-L_i+Lpre_i, ...+T_i+Ta_i)
        # (bug 9/10 : vis_end manquait +Lp, faux des que pre_ids_list est fourni non-vide,
        # ce que fait maintenant eval_tennis.run_eval en mode REORDER_VISUAL.)
        vis_start = torch.tensor([Lmax - L + Lp for L, Lp in zip(Ls, Lpres)], device=device, dtype=torch.long)
        vis_end = torch.tensor([Lmax - L + Lp + T + Ta for L, Lp, T, Ta in zip(Ls, Lpres, Ts, Tas)], device=device, dtype=torch.long)
        if vis_time_pos_list is not None:
            pos = pos.float()
            for i, (s, T, L, Lp, Ta) in enumerate(zip(vis_start.tolist(), Ts, Ls, Lpres, Tas)):
                vtp = vis_time_pos_list[i].to(device).float()
                # +Lp (bug 9 oct) : vtp est relatif (demarre a 0) ; sans le decalage la
                # position du bloc visuel recule au lieu de continuer apres le pre-texte.
                pos[i, s:s + T] = Lp + vtp
                self._audio_rope_pos(pos, i, s, T, Ta, Lp, vtp, audio_list)
                txt_start = Lp + float(torch.ceil(vtp.max()).item()) + 1.0 if T > 0 else float(Lp)
                # meme fix que spot_and_caption_batch : txt_len = L - Lp - T - Ta (post-texte seul).
                txt_len = L - Lp - T - Ta
                if txt_len > 0:
                    pos[i, s + T + Ta:s + T + Ta + txt_len] = txt_start + torch.arange(txt_len, device=device, dtype=torch.float32)
        if self.bidir:
            prefix_mask = prefix_attention_dict(Lmax, vis_start, vis_end, att,
                                                dtype=inp.dtype, device=device)
        else:
            prefix_mask = att
        out = self.qwen(inputs_embeds=inp, attention_mask=prefix_mask, position_ids=pos,
                        output_hidden_states=True)
        h = out.hidden_states[-1].float()                       # (B, Lmax, H)
        res = []
        for i in range(len(feats)):
            T, L = Ts[i], Ls[i]
            start = Lmax - L + Lpres[i]                         # first visual token (left pad + pre-text)
            vis_h = h[i, start:start + T].unsqueeze(0)         # (1, T, H)
            coarse = self.coarse_head(vis_h)[0]                 # (T, 2)
            groups = {k: v[0] for k, v in self.group_heads(vis_h).items()}
            res.append((coarse, groups, vis_h[0]) if return_hidden else (coarse, groups))
        return res

    # ----------------------------------------------------------------- #
    # BATCHED fused spotting + captioning. Manual prefill (bidirectional visual
    # mask, cf. bidir_attn.py) + manual decode loop, greedy (num_beams=1) or
    # beam search (num_beams>1). Le masque bidirectionnel ne s'applique QU'AU
    # PREFILL (avant toute divergence entre faisceaux) ; une fois le cache
    # K/V construit, chaque pas de décodage est causal standard (aucun
    # masque spécial requis, cf. bidir_attn.py docstring), le beam search
    # n'a donc besoin de toucher que la boucle de décodage, pas le prefill
    # ni les têtes de spot (calculées une seule fois depuis `h0`, identiques
    # quel que soit num_beams). S'appuie sur `Cache.reorder_cache()` (simple
    # `index_select` déjà fourni par transformers pour son propre beam
    # search) pour DEUX choses : dupliquer le cache après le prefill
    # (B -> B*num_beams, indices répétés) ET réordonner les faisceaux à
    # chaque pas (indices des parents retenus), même mécanisme, deux
    # usages (23-24/09, cf. methodo.md).
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def spot_and_caption_batch(self, feats, prefix_ids_list, device,
                                max_new=96, num_beams=1, vis_time_pos_list=None,
                                length_alpha=1.0, rep_penalty=1.0, pre_ids_list=None, audio_list=None,
                                return_cands=False, pad_to=None):
        """pad_to (03/11, test invariance/vitesse) : force Lmax = pad_to (shape CONSTANTE, independante
        de la composition du batch) au lieu de max(Ls) (shape = f(ce qui est groupe ensemble),
        c'est cette dependance qui fait diverger bs>1 entre compositions differentes, cf. set_invariant_numerics).
        None (defaut) = inchange. Hypothese testee : pad_to fixe devrait restaurer l'invariance a bs>1."""
        """Returns a list (len B) of dicts:
              {"coarse_logits": (T,2), "group_logits": {axis:(T,·)}, "gen": LongTensor,
               "gen_score": float, ["cands": [(list[int] ids, float norm_score), ...]]}
        return_cands (25/10, inference seule) : False -> inchange. True -> ajoute "cands" = TOUS les
        faisceaux finis du sample (ids tronques a EOS inclus + score normalise par longueur), le
        1er etant celui retenu par `best`, pour le reranking MBR / l'oracle hors-ligne
        (eval_dynmem_full.run_dynmem(mbr=...)). num_beams=1 -> un seul candidat.
        length_alpha peut etre un float (inchange) ou une liste/tuple de B floats (25/10) : alpha PAR
        SAMPLE (ex. alpha plus ELEVE pour un clip predit "faute de 1er service" : mesure 25/10 sur le
        ckpt SHORT, hyp/ref = 0.84 sur ces clips contre 0.93-0.95 sur les echanges, 46 % d'entre eux
        sous 0.8), meme formule score/len**alpha, appliquee ligne a ligne.
        gen_score (9 oct, confidence gating) : score de confiance de la caption
        generee, homogene entre les deux chemins de decode = LOG-PROB MOYENNE PAR
        TOKEN de la sequence retenue (EOS inclus), donc toujours <= 0, plus proche
        de 0 = plus confiant.
          - num_beams>1 : score du meilleur faisceau normalise par longueur
            (norm_scores[b, best[b]] ; avec length_alpha=1.0 c'est exactement la
            log-prob moyenne par token, avec un autre alpha c'est beam_score/len**alpha).
          - num_beams=1 : log-prob moyenne des tokens argmax effectivement generes
            (calculee en ligne pendant le decode greedy, cout nul).
        Ce champ est purement informatif : il n'affecte ni le spotting ni la
        caption. Il sert a eval_dynmem_full.py --conf_threshold pour ne pas
        reinjecter dans S_t / L_t les points de faible confiance.
        The [visual|prompt] block is LEFT-padded (correct for batched decoding); the
        prompt hidden states come from the manual prefill forward.
        vis_time_pos_list (optionnel, 29/09) : cf. spot_batch, positions RoPE réelles du bloc
        visuel, pour la cohérence avec un modèle entraîné avec RoPE temporel."""
        self.eval()
        B = len(feats)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        eos_id = self.tok.eos_token_id
        inp, att, Ts, Ls, Lpres, Tas = self._pack_visual_prompt(feats, prefix_ids_list, device,
                                                                left_pad=True, pre_ids_list=pre_ids_list,
                                                                audio_list=audio_list, pad_to=pad_to)
        Lmax = inp.shape[1]
        vis_start = torch.tensor([Lmax - L + Lp for L, Lp in zip(Ls, Lpres)], device=device, dtype=torch.long)
        vis_end = torch.tensor([Lmax - L + Lp + T + Ta for L, Lp, T, Ta in zip(Ls, Lpres, Ts, Tas)], device=device, dtype=torch.long)
        if self.bidir:
            prefix_mask = prefix_attention_dict(Lmax, vis_start, vis_end, att,
                                                dtype=inp.dtype, device=device)
        else:
            prefix_mask = att
        pos = (att.long().cumsum(-1) - 1).clamp_min(0)
        if vis_time_pos_list is not None:
            pos = pos.float()
            for i, (s, T, L, Lp, Ta) in enumerate(zip(vis_start.tolist(), Ts, Ls, Lpres, Tas)):
                vtp = vis_time_pos_list[i].to(device).float()
                # +Lp (bug 9 oct, meme famille que le fix txt_len ci-dessous) : vtp est
                # relatif (demarre a 0) ; sans le decalage la position du bloc visuel
                # recule au lieu de continuer apres le pre-texte.
                pos[i, s:s + T] = Lp + vtp
                self._audio_rope_pos(pos, i, s, T, Ta, Lp, vtp, audio_list)
                txt_start = Lp + float(torch.ceil(vtp.max()).item()) + 1.0 if T > 0 else float(Lp)
                # post-texte seulement (pre-texte, s'il existe, garde sa position sequentielle
                # d'origine posee par cumsum ci-dessus), txt_len = L - Lp - T - Ta, PAS L - T
                # (bug 9/10 : sans le -Lp, le slice [s+T, s+L) deborde de Lp colonnes au-dela
                # de Lmax quand REORDER_VISUAL est actif, RuntimeError de taille).
                txt_len = L - Lp - T - Ta
                if txt_len > 0:
                    pos[i, s + T + Ta:s + T + Ta + txt_len] = txt_start + torch.arange(txt_len, device=device, dtype=torch.float32)

        # ---- prefill (bidirectionnel sur le bloc visuel), IDENTIQUE quel
        # que soit num_beams : la divergence entre faisceaux ne commence
        # qu'après. --------------------------------------------------------#
        out = self.qwen(inputs_embeds=inp, attention_mask=prefix_mask, position_ids=pos,
                        use_cache=True, output_hidden_states=True)
        h0 = out.hidden_states[-1].float()                      # (B, Lmax, H)
        cache = out.past_key_values
        next_logits = self.qwen.lm_head(out.hidden_states[-1][:, -1:]).float()  # (B,1,V)

        if num_beams == 1:
            # ---- decode GREEDY (chemin d'origine, inchangé) --------------- #
            res_gen = [[] for _ in range(B)]
            done = torch.zeros(B, dtype=torch.bool, device=device)
            # position du prochain token = dernière position du prefill + 1. Comme le batch est
            # left-paddé, le dernier token valide est TOUJOURS en colonne Lmax-1 pour tous les
            # samples -> équivaut exactement à `att.sum(dim=1)` quand pos=rang entier (cf. preuve
            # dans le commentaire de spot_batch), mais reste correct avec des positions RoPE
            # temporelles réelles (29/09) au lieu de recompter les tokens.
            cur_pos = pos[:, -1] + 1
            cur_att = att.clone()

            # Confiance greedy (9 oct) : somme des log-probs des tokens argmax
            # retenus + nombre de tokens, par sample -> gen_score = moyenne.
            lp_sum = torch.zeros(B, dtype=torch.float, device=device)
            lp_cnt = torch.zeros(B, dtype=torch.float, device=device)

            first_lp = torch.log_softmax(next_logits[:, -1], dim=-1)   # (B,V)
            next_tok = next_logits[:, -1].argmax(-1)            # (B,)
            next_lp = first_lp.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)  # (B,)
            for step in range(max_new):
                for i in range(B):
                    if not done[i]:
                        res_gen[i].append(int(next_tok[i]))
                active = ~done
                lp_sum = lp_sum + torch.where(active, next_lp, torch.zeros_like(next_lp))
                lp_cnt = lp_cnt + active.float()
                done = done | (next_tok == eos_id)
                if bool(done.all()):
                    break

                cur_att = torch.cat([cur_att, (~done).long().unsqueeze(1)], dim=1)
                step_pos = cur_pos.unsqueeze(1)                # (B,1), next position per sample
                cur_pos = cur_pos + 1
                tok_embeds = self.embed(next_tok).unsqueeze(1)  # (B,1,H)
                # Causal decode step: a single new query position, standard causal
                # semantics against the whole (correctly bidirectional-on-vis) cache
                # -> no custom mask needed, plain 2D padding mask suffices here.
                out = self.qwen(inputs_embeds=tok_embeds, attention_mask=cur_att,
                                position_ids=step_pos, past_key_values=cache,
                                use_cache=True)
                cache = out.past_key_values
                logits = out.logits[:, -1].float()
                next_tok = logits.argmax(-1)
                next_lp = torch.log_softmax(logits, dim=-1).gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
                next_tok = torch.where(done, torch.full_like(next_tok, pad_id), next_tok)

            gens = [torch.tensor(g, dtype=torch.long, device=device) for g in res_gen]
            gen_scores = (lp_sum / lp_cnt.clamp_min(1.0)).tolist()   # log-prob moyenne / token
            cands_all = [[(list(g), float(s))] for g, s in zip(res_gen, gen_scores)]
        else:
            # ---- decode BEAM SEARCH ---------------------------------------- #
            assert hasattr(cache, "reorder_cache"), (
                "past_key_values doit être un Cache (transformers) exposant "
                "reorder_cache() pour le beam search, reçu "
                f"{type(cache)}")
            nb = num_beams
            V = next_logits.shape[-1]

            # Duplique B -> B*nb (indices répétés, ex. [0,0,0,0,0,1,1,1,1,1]
            # pour B=2/nb=5) : reorder_cache() n'exige pas une permutation,
            # un simple index_select suffit à dupliquer.
            expand_idx = torch.arange(B, device=device).repeat_interleave(nb)
            cache.reorder_cache(expand_idx)
            cur_att = att.index_select(0, expand_idx).clone()   # (B*nb, Lmax)
            cur_pos = (pos[:, -1] + 1).index_select(0, expand_idx)  # (B*nb,), cf. cur_pos greedy

            # Étape 0 : les nb copies d'un même sample ont un prefill
            # IDENTIQUE -> il faut choisir nb tokens DISTINCTS depuis LA MÊME
            # distribution (pas argmax x nb, qui donnerait nb fois le même
            # token), cas particulier classique de l'initialisation d'un
            # beam search.
            first_logits = next_logits[:, -1].index_select(0, expand_idx)  # (B*nb, V)
            logprobs0 = torch.log_softmax(first_logits, dim=-1).view(B, nb, V)[:, 0, :]  # (B, V)
            topv, topi = logprobs0.topk(nb, dim=-1)              # (B, nb)
            beam_scores = topv.reshape(-1)                       # (B*nb,)
            next_tok = topi.reshape(-1)                          # (B*nb,)

            res_gen = [[int(next_tok[i])] for i in range(B * nb)]
            done = (next_tok == eos_id)
            next_tok = torch.where(done, torch.full_like(next_tok, pad_id), next_tok)

            for step in range(1, max_new):
                if bool(done.all()):
                    break
                cur_att = torch.cat([cur_att, (~done).long().unsqueeze(1)], dim=1)
                step_pos = cur_pos.unsqueeze(1)
                cur_pos = cur_pos + 1
                tok_embeds = self.embed(next_tok).unsqueeze(1)
                out = self.qwen(inputs_embeds=tok_embeds, attention_mask=cur_att,
                                position_ids=step_pos, past_key_values=cache,
                                use_cache=True)
                cache = out.past_key_values
                logits = out.logits[:, -1].float()               # (B*nb, V)
                if rep_penalty != 1.0:
                    for j in range(B * nb):
                        if res_gen[j]:
                            seen = torch.tensor(sorted(set(res_gen[j])), device=device)
                            vals = logits[j, seen]
                            logits[j, seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
                logprobs = torch.log_softmax(logits, dim=-1)

                # Faisceaux déjà terminés : gelés (seul pad_id a un coût nul,
                # le reste -inf) -> leur score cumulé n'évolue plus et ils ne
                # peuvent générer que du pad, ils restent candidats à leur
                # propre score inchangé sans jamais être sélectionnés deux fois.
                if bool(done.any()):
                    frozen = torch.full_like(logprobs, float("-inf"))
                    frozen[:, pad_id] = 0.0
                    logprobs = torch.where(done.unsqueeze(-1), frozen, logprobs)

                cand_scores = (beam_scores.unsqueeze(-1) + logprobs).view(B, nb * V)
                topv, topi = cand_scores.topk(nb, dim=-1)         # (B, nb)
                parent = topi // V                                # (B, nb) in [0, nb)
                chosen = (topi % V).reshape(-1)                   # (B*nb,)
                batch_off = (torch.arange(B, device=device) * nb).unsqueeze(-1)
                flat_parent = (parent + batch_off).reshape(-1)    # (B*nb,) indices dans l'ordre B*nb COURANT

                cache.reorder_cache(flat_parent)
                cur_att = cur_att.index_select(0, flat_parent)
                cur_pos = cur_pos.index_select(0, flat_parent)
                done = done.index_select(0, flat_parent)
                res_gen = [res_gen[int(flat_parent[j])] + [int(chosen[j])]
                          for j in range(B * nb)]

                next_tok = chosen
                beam_scores = topv.reshape(-1)
                done = done | (next_tok == eos_id)
                next_tok = torch.where(done, torch.full_like(next_tok, pad_id), next_tok)

            # Meilleur faisceau par sample (score normalisé par longueur,
            # évite de favoriser systématiquement les séquences courtes).
            def _real_len(seq):
                return seq.index(eos_id) + 1 if eos_id in seq else len(seq)
            lengths = torch.tensor([_real_len(res_gen[i]) for i in range(B * nb)],
                                   device=device, dtype=torch.float)
            if isinstance(length_alpha, (list, tuple)):
                assert len(length_alpha) == B, (len(length_alpha), B)
                alpha_t = torch.tensor(length_alpha, device=device, dtype=torch.float).repeat_interleave(nb)
            else:
                alpha_t = float(length_alpha)
            norm_scores = (beam_scores / lengths.clamp_min(1) ** alpha_t).view(B, nb)
            best = norm_scores.argmax(dim=-1)                     # (B,)
            # gen_score (9 oct) : score normalise du faisceau retenu (= log-prob
            # moyenne / token si length_alpha=1.0).
            gen_scores = norm_scores.gather(-1, best.unsqueeze(-1)).squeeze(-1).tolist()

            gens = []
            cands_all = []
            for b in range(B):
                seq = res_gen[b * nb + int(best[b])]
                if eos_id in seq:
                    seq = seq[:seq.index(eos_id) + 1]
                gens.append(torch.tensor(seq, dtype=torch.long, device=device))
                if return_cands:
                    order = norm_scores[b].argsort(descending=True).tolist()   # best en premier
                    cl = []
                    for j in order:
                        s = res_gen[b * nb + j]
                        if eos_id in s:
                            s = s[:s.index(eos_id) + 1]
                        cl.append((list(s), float(norm_scores[b, j])))
                    cands_all.append(cl)

        res = []
        for i in range(B):
            T, L = Ts[i], Ls[i]
            start = Lmax - L + Lpres[i]                         # first visual token (left pad + pre-text)
            vis_h = h0[i, start:start + T].unsqueeze(0)         # (1, T, H)
            coarse = self.coarse_head(vis_h)[0]                 # (T, 2)
            groups = {k: v[0] for k, v in self.group_heads(vis_h).items()}
            r = {"coarse_logits": coarse, "group_logits": groups, "gen": gens[i],
                 "gen_score": float(gen_scores[i])}
            if return_cands:
                r["cands"] = cands_all[i]
            res.append(r)
        return res

    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def spot_and_caption_batch_multi(self, segments_list, device, max_new=96, num_beams=1):
        """Équivalent spot_and_caption_batch() pour la mémoire longue (frames),
        segments_list : liste (len B) de listes de segments ordonnées
        [mem_ancien, ..., mem_récent, COURANT] (même format que forward_multi,
        sans coarse_label/fine_label/loss_mask ici, génération seulement).
        Retourne une liste (len B) de {"coarse_logits","group_logits","gen"},
        exactement comme spot_and_caption_batch, pour réutiliser telle quelle
        toute la chaîne d'éval existante (decode_pred_events, compute_edit_and_f1evt,
        caption_metrics...). Seul le decode GREEDY est implémenté pour l'instant
        (num_beams>1 lève NotImplementedError, le beam multi-segments suit le
        même principe que spot_and_caption_batch mais n'a pas encore été
        généralisé)."""
        if num_beams != 1:
            raise NotImplementedError(
                "beam search pas encore implémenté pour la mémoire longue (multi-segments), "
                "greedy seulement (num_beams=1) pour l'instant.")
        self.eval()
        B = len(segments_list)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        eos_id = self.tok.eos_token_id

        inp, att, seg_ids, pos, cur_vis_range = self._pack_multi(segments_list, device, left_pad=True)
        Lmax = inp.shape[1]
        if self.bidir:
            prefix_mask = prefix_attention_dict_multi(Lmax, seg_ids, att, dtype=inp.dtype, device=device)
        else:
            prefix_mask = att

        out = self.qwen(inputs_embeds=inp, attention_mask=prefix_mask, position_ids=pos,
                        use_cache=True, output_hidden_states=True)
        h0 = out.hidden_states[-1].float()
        cache = out.past_key_values
        next_logits = self.qwen.lm_head(out.hidden_states[-1][:, -1:]).float()

        res_gen = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=device)
        cur_pos = pos[:, -1] + 1
        cur_att = att.clone()
        # gen_score (9 oct) : log-prob moyenne / token des tokens greedy, cf. spot_and_caption_batch.
        lp_sum = torch.zeros(B, dtype=torch.float, device=device)
        lp_cnt = torch.zeros(B, dtype=torch.float, device=device)
        next_tok = next_logits[:, -1].argmax(-1)
        next_lp = torch.log_softmax(next_logits[:, -1], dim=-1).gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
        for step in range(max_new):
            for i in range(B):
                if not done[i]:
                    res_gen[i].append(int(next_tok[i]))
            active = ~done
            lp_sum = lp_sum + torch.where(active, next_lp, torch.zeros_like(next_lp))
            lp_cnt = lp_cnt + active.float()
            done = done | (next_tok == eos_id)
            if bool(done.all()):
                break
            cur_att = torch.cat([cur_att, (~done).long().unsqueeze(1)], dim=1)
            step_pos = cur_pos.unsqueeze(1)
            cur_pos = cur_pos + 1
            tok_embeds = self.embed(next_tok).unsqueeze(1)
            out = self.qwen(inputs_embeds=tok_embeds, attention_mask=cur_att,
                            position_ids=step_pos, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits[:, -1].float()
            next_tok = logits.argmax(-1)
            next_lp = torch.log_softmax(logits, dim=-1).gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            next_tok = torch.where(done, torch.full_like(next_tok, pad_id), next_tok)

        gens = [torch.tensor(g, dtype=torch.long, device=device) for g in res_gen]
        gen_scores = (lp_sum / lp_cnt.clamp_min(1.0)).tolist()

        res = []
        for i in range(B):
            rs, re = cur_vis_range[i]
            vis_h = h0[i, rs:re].unsqueeze(0)                    # (1, T, H), point COURANT seulement
            coarse = self.coarse_head(vis_h)[0]
            groups = {k: v[0] for k, v in self.group_heads(vis_h).items()}
            res.append({"coarse_logits": coarse, "group_logits": groups, "gen": gens[i],
                        "gen_score": float(gen_scores[i])})
        return res

    # ----------------------------------------------------------------- #
    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.qwen.save_pretrained(path)
        torch.save({
            "proj_visual": self.proj_visual.state_dict(),
            "coarse_head": self.coarse_head.state_dict(),
            "group_heads": self.group_heads.state_dict(),
        }, os.path.join(path, "custom_heads.pt"))
        if self.proj_audio is not None:
            self.save_audio(path)

    # ---- adaptateur audio (23/10) : fichier SEPARE proj_audio.pt, custom_heads.pt reste au format d'origine ---- #
    def save_audio(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save({"proj_audio": self.proj_audio.state_dict(),
                    "audio_dim": int(self.proj_audio.mu.numel())}, os.path.join(path, "proj_audio.pt"))

    def load_audio(self, path):
        f = os.path.join(path, "proj_audio.pt")
        self.proj_audio.load_state_dict(torch.load(f, map_location="cpu")["proj_audio"])
        print(f"[model] adaptateur audio charge depuis {f}", flush=True)

    def load(self, path):
        from peft import PeftModel
        base = self.qwen.get_base_model()
        # is_trainable=True est REQUIS, PeftModel.from_pretrained() charge l'adaptateur
        # GELÉ par défaut (is_trainable=False, pensé pour l'inférence). Sans ce flag, le
        # LoRA rechargé ne recevait plus JAMAIS de gradient après un .load() (bug trouvé
        # le 29/09, jamais corrigé avant : touchait --init_from ET --resume).
        self.qwen = PeftModel.from_pretrained(base, path, is_trainable=True)
        ckpt = torch.load(os.path.join(path, "custom_heads.pt"), map_location="cpu")
        self.proj_visual.load_state_dict(ckpt["proj_visual"])
        self.coarse_head.load_state_dict(ckpt["coarse_head"])
        self.group_heads.load_state_dict(ckpt["group_heads"])
        if self.proj_audio is not None and os.path.isfile(os.path.join(path, "proj_audio.pt")):
            self.load_audio(path)
