#!/usr/bin/env python3
"""
extract_pretrained_e2e_features.py
====================================
Per-clip feature cache (T, 2560) fp16 for stage 2 (train_curriculum_te_qa.py) and for every
feature-based evaluation, computed with the stage-1 frame encoder (`weights/pt_4c/encoder.pt`:
DINOv2 ViT-S/14 + 4 refine blocks + attention pooling). Run ONCE per set of clips.

  python scripts/features/extract_pretrained_e2e_features.py \
      --json_paths data/GT_TE_train_events_realigned.json data/GT_TE_test_events_realigned.json \
      --clips_root <dir of <video>.mp4> --encoder_ckpt weights/pt_4c/encoder.pt --out_dir feat_cache \
      [--source_videos_dir <dir of full match videos>]


Clip ENTIER (pas de fenêtres) jusqu'à --max_frames, comme les autres caches SpotCap.
Nommage : {video}__{backbone}_s1_m{max_frames}.pt, (T,pool_dim) fp16, {backbone} = --backbone
(ex. dinov2_vits14, ou dinov3_vits16plus depuis le 25/10) ; train_curriculum_te_qa.py doit recevoir
le MEME nom via --dino_backbone pour retrouver ce cache (cf. dataset_tennis_caption.py).
"""
# --- SpotCap release: make the `spotcap` package importable without installing it.
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import os, sys, json, argparse
import torch, decord
decord.bridge.set_bridge("torch")
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotcap.pretrain_e2e import FrameEncoder

STRIDE = 1


class DS(Dataset):
    """One item per clip. `ext` maps a clip name to its `spot_info.clip_extended` entry (v2 annotations):
    those clips end AFTER the last frame of their .mp4, so their frames are read from the source match
    video when --source_videos_dir is given."""
    def __init__(self, videos, root, crop_dim, max_frames, ext=None, src_root=None):
        self.v, self.root, self.dim, self.maxf = videos, root, crop_dim, max_frames
        self.ext, self.src_root = ext or {}, src_root

    def __len__(self):
        return len(self.v)

    def __getitem__(self, i):
        video = self.v[i]
        try:
            e = self.ext.get(video) if self.src_root else None
            if e is not None:
                match = video.rsplit("_", 2)[0]
                vr = decord.VideoReader(os.path.join(self.src_root, match + ".mp4"),
                                        width=self.dim, height=self.dim)
                a = int(e["source_start_frame"])
                b = min(int(e["source_new_end_frame"]), len(vr) - 1)
                idx = list(range(a, b + 1))[:self.maxf]
            else:
                vr = decord.VideoReader(os.path.join(self.root, video + ".mp4"),
                                        width=self.dim, height=self.dim)
                idx = list(range(min(len(vr), self.maxf)))
            fr = vr.get_batch(idx).permute(0, 3, 1, 2).contiguous()  # uint8 (T,3,H,W)
            return {"video": video, "frames": fr, "extended": e is not None}
        except Exception as e:
            return {"video": video, "frames": None, "err": str(e)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json_paths", nargs="+", required=True)
    p.add_argument("--clips_root", required=True)
    p.add_argument("--encoder_ckpt", default=None,
                   help="ex: runs/pretrain_e2e_r256/best/encoder.pt, omis = AttnPool ALEATOIRE, "
                        "backbone DINOv2 generique seulement (aucun pre-entrainement, 2 oct.)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--backbone", default="dinov2_vits14")
    p.add_argument("--pool_dim", type=int, default=2560, help="dim de sortie de l'AttnPool du encoder.pt (2560 dans SpotCap_GT)")
    p.add_argument("--source_videos_dir", default=None,
                   help="directory of the full source match videos <match_id>.mp4. Only used for the clips "
                        "whose annotation carries spot_info.clip_extended (v2 annotations: 125 train / 34 test "
                        "clips end after the last frame of their .mp4). Without it those clips keep the "
                        "features of their original, shorter .mp4.")
    p.add_argument("--pool_extra_layers", type=int, default=4,
                   help="(25/10) nombre de TokenRefineLayer dans l'encoder.pt a charger, doit matcher "
                        "exactement --pool_extra_layers utilise au pretrain, sinon load_state_dict echoue.")
    p.add_argument("--max_frames", type=int, default=2048)
    p.add_argument("--crop_dim", type=int, default=224)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=12)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    vids, ext = {}, {}
    for jp in a.json_paths:
        for c in json.load(open(jp)):
            vids[c["video"]] = 1
            e = (c.get("spot_info") or {}).get("clip_extended")
            if e:
                ext[c["video"]] = e
    if ext:
        print(f"[data] {len(ext)} clips with an extended end -> "
              + (f"read from {a.source_videos_dir}" if a.source_videos_dir else
                 "NO --source_videos_dir: features limited to the original .mp4"), flush=True)
    # (25/10) tag = a.backbone (et non plus fige a "dinov2_vits14") : plusieurs backbones
    # coexistent desormais (DINOv3) et doivent produire des noms de fichiers distincts --
    # train_curriculum_te_qa.py doit recevoir le MEME --dino_backbone pour retrouver ce cache.
    outp = lambda v: os.path.join(a.out_dir, f"{v}__{a.backbone}_s{STRIDE}_m{a.max_frames}.pt")
    todo = [v for v in sorted(vids) if not os.path.exists(outp(v))]
    print(f"[data] {len(vids)} clips, {len(todo)} à extraire", flush=True)

    device = "cuda"
    model = FrameEncoder(a.backbone, a.pool_dim, chunk=a.chunk, grad_ckpt=False,
                        pool_extra_layers=a.pool_extra_layers).to(device)
    if a.encoder_ckpt:
        sd = torch.load(a.encoder_ckpt, map_location=device)
        model.load_state_dict(sd)
        print(f"[encoder] chargé depuis {a.encoder_ckpt}", flush=True)
    else:
        print("[encoder] AUCUN checkpoint, AttnPool aleatoire (poids d'init), "
              "backbone DINOv2 generique (torch.hub), zero pre-entrainement", flush=True)
    model.eval()

    dl = DataLoader(DS(todo, a.clips_root, a.crop_dim, a.max_frames, ext, a.source_videos_dir), batch_size=None,
                    num_workers=a.num_workers, collate_fn=lambda b: b,
                    pin_memory=True, prefetch_factor=4)
    ok = err = 0
    with torch.no_grad():
        for it in tqdm(dl, total=len(todo), mininterval=30):
            if it["frames"] is None:
                print(f"[erreur] {it['video']}: {it.get('err')}", flush=True); err += 1; continue
            x = it["frames"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feat = model(x)                      # (T, pool_dim)
            torch.save(feat.half().cpu(), outp(it["video"])); ok += 1
    print(f"[fin] ok={ok} erreurs={err}", flush=True)


if __name__ == "__main__":
    main()
