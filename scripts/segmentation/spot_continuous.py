#!/usr/bin/env python3
"""Automatic point segmentation of a CONTINUOUS match video with the SpotCap spotting head.

No dedicated segmentation model: the per-frame shot / no-shot `coarse_head` of a SpotCap checkpoint
is run over the whole video in overlapping sliding windows, and bursts of detected shots are grouped
into points.

  1. frames (224x224) -> SpotCap frame encoder (DINOv2 ViT-S/14 + "4c" adapter, `encoder.pt`)
     -> one 2560-d feature per frame, computed ONCE for the whole video (independent of windowing);
  2. windows of `window` frames every `stride` frames -> Qwen3-4B+LoRA -> coarse_head, with an EMPTY
     text prefix (spotting only) ; overlapping per-frame shot probabilities are averaged ("mean") ;
  3. peaks (prob > thresh, local maximum) -> consecutive peaks closer than `merge_gap` frames form one
     point -> segment = [first peak - pad_start, last peak + pad_end].
  4. near-segment merge (`merge_near`): `merge_gap` above is checked on the RAW peaks, before padding
     is added, so two segments whose raw-peak gap is just over `merge_gap` can still end up only a
     few frames apart once each one's own `pad_end`/`pad_start` is added, which looks like one
     uninterrupted point while being counted as two. Any two consecutive (already padded) segments
     closer than `pad_merge_gap` frames are merged into one.
  5. tail hysteresis (`relax_tail`): a point's last shot is sometimes read below `thresh`; any
     sub-threshold peak (prob > t_low) chained within `relax_window` frames of the segment's last
     peak extends the segment end to that peak + `pad_low`, capped before the next segment, never
     merges two points, only recovers a likely-missed final shot.

Validated configuration ("C_overlap_calibre", `DEFAULT_HP` below): window=512, stride=256, agg=mean,
thresh=0.99, merge_gap=150, pad_start=60, pad_end=75, t_low=0.9, relax_window=150, pad_low=25.
Calibrated on 3 matches, then measured on 3 held-out matches (697 GT points): precision 0.791 /
recall 0.986 / F1 0.878 (greedy IoU>=0.3 matching, see eval_segments.py) before tail hysteresis;
see the README for the recall/purity/false-positive numbers measured with it enabled. All
frame counts assume ~25 fps footage (the calibration data); the hyper-parameters are NOT rescaled for
other frame rates.

`pad_merge_gap=50` (step 4) was added later, on top of this calibration, after a manual review of
109 held-out, zero-ground-truth-overlap segments across 3 matches found several instances of one
real point split into two counted segments by exactly this padding effect (worst case found: a
159-frame raw gap against `merge_gap=150` left a 24-frame padded gap between two segments that were
visually one uninterrupted 14s rally). It is not part of the original calibration and was not
re-tuned with it: it only ever merges, so it cannot lower recall. Measured on 6 held-out matches
(segments.json re-derived from the already computed peaks, no re-inference): 0 to 11 merges per
match (AO2024 11, RG2021 3, USO2021 4, the other 3 matches 0), no case found where it merged two
genuinely different points.

Weights: nothing specific to segmentation. It needs
  --encoder_ckpt  weights/pt_4c/encoder.pt                 (stage-1 frame encoder, shared by all FT variants)
  --heads_ckpt    weights/ft_pt_spot_longmem          (adapter_model.safetensors + custom_heads.pt)
The numbers above were obtained with the `best` checkpoint of the long-memory run
(`ft_pt_spot_longmem`); any spot-enabled SpotCap checkpoint trained on the same encoder loads,
but the thresholds were only calibrated for that one.

Usage:
  python scripts/segmentation/spot_continuous.py --video match.mp4 --out_dir out/ [--device cuda:0]
Outputs: out/segments.json, out/cache/feats_all_fp16.npy (per-frame features, reused by the caption
stage of full_inference.py; ~5 kB per frame, i.e. ~0.8 GB for a 1h45 match), out/cache/spot_probs.npz.

Dependencies: torch, transformers, peft, safetensors, decord, numpy; `ffprobe` (ffmpeg) on PATH is
used to read the frame rate when available (falls back to decord otherwise).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

DEFAULT_ENCODER = os.path.join(_REPO, "weights", "pt_4c", "encoder.pt")
DEFAULT_HEADS = os.path.join(_REPO, "weights", "ft_pt_spot_longmem")
DEFAULT_ELEMENTS = os.path.join(_REPO, "data", "elements.json")
QWEN_NAME = "Qwen/Qwen3-4B-Base"

DEFAULT_HP = dict(window=512, stride=256, agg="mean", thresh=0.99, merge_gap=150,
                  pad_start=60, pad_end=75, min_peaks=1, t_low=0.9, relax_window=150, pad_low=25,
                  pad_merge_gap=50)


# --------------------------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------------------------- #
def load_model(device, encoder_ckpt=DEFAULT_ENCODER, heads_ckpt=DEFAULT_HEADS, elements_json=DEFAULT_ELEMENTS):
    """-> (frame encoder, UnifiedTennisModel) in eval mode. The encoder and the heads must come from
    the same lineage (heads trained on features of this encoder): pt_4c/encoder.pt for every
    ft_pt_* checkpoint of this repository."""
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from spotcap.pretrain_e2e import FrameEncoder
    from spotcap.model_qwen import UnifiedTennisModel, resolve_proj

    proj, vis_dim = resolve_proj("auto", 2560, heads_ckpt, who="segmentation")
    encoder = FrameEncoder("dinov2_vits14", vis_dim, chunk=128, grad_ckpt=False, pool_extra_layers=4).to(device)
    encoder.load_state_dict(torch.load(encoder_ckpt, map_location=device))
    vocab = json.load(open(elements_json))
    model = UnifiedTennisModel(qwen_name=QWEN_NAME, vis_dim=vis_dim, n_classes=len(vocab),
                               lora_r=256, lora_alpha=512, proj=proj).to(device)
    set_peft_model_state_dict(model.qwen, load_file(os.path.join(heads_ckpt, "adapter_model.safetensors")))
    ck = torch.load(os.path.join(heads_ckpt, "custom_heads.pt"), map_location=device)
    model.proj_visual.load_state_dict(ck["proj_visual"])
    model.coarse_head.load_state_dict(ck["coarse_head"])
    model.group_heads.load_state_dict(ck["group_heads"])
    encoder.eval()
    model.eval()
    return encoder, model


def _to_tensor(batch):
    if hasattr(batch, "asnumpy"):
        batch = batch.asnumpy()
    if not torch.is_tensor(batch):
        batch = torch.from_numpy(batch)
    return batch.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def encode_frames(encoder, frames_uint8, device, chunk=128):
    """frames_uint8: (T,3,224,224) uint8 tensor -> (T, vis_dim) float32 cpu features."""
    feats = []
    for i in range(0, frames_uint8.shape[0], chunk):
        f = frames_uint8[i:i + chunk].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats.append(encoder(f).float().cpu())
    return torch.cat(feats, dim=0)


def video_fps(path):
    """Average frame rate: ffprobe when available, decord otherwise."""
    try:
        out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                       "stream=avg_frame_rate", "-of", "json", path])
        n, d = json.loads(out)["streams"][0]["avg_frame_rate"].split("/")
        return float(n) / float(d)
    except Exception:
        import decord
        return float(decord.VideoReader(path).get_avg_fps())


def encode_video(encoder, video, device, cache_path=None, decode_chunk=1024, log_every=10):
    """Per-frame features of the WHOLE video, fp16, (N, vis_dim). Saved to / reloaded from `cache_path`."""
    if cache_path and os.path.exists(cache_path):
        return torch.from_numpy(np.load(cache_path))
    import decord
    vr = decord.VideoReader(video, width=224, height=224, num_threads=8)
    n = len(vr)
    t0 = time.time()
    fl = []
    for s in range(0, n, decode_chunk):
        fr = _to_tensor(vr.get_batch(list(range(s, min(s + decode_chunk, n)))))
        fl.append(encode_frames(encoder, fr, device).half())
        if len(fl) % log_every == 0:
            print(f"  [encode] {s}/{n} frames {time.time() - t0:.0f}s", flush=True)
    feats = torch.cat(fl)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp = cache_path + ".tmp.npy"
        np.save(tmp, feats.numpy())
        os.replace(tmp, cache_path)
    print(f"[encode] {tuple(feats.shape)} in {time.time() - t0:.0f}s", flush=True)
    return feats


# --------------------------------------------------------------------------------------------- #
# sliding-window spotting
# --------------------------------------------------------------------------------------------- #
@torch.no_grad()
def run_config(model, feats, window, stride, device, bs=8):
    """Sliding-window coarse_head inference. feats: (N, vis_dim) cpu tensor.
    -> 3 per-frame shot-probability arrays (N,), one per aggregation over the overlaps:
       mean, max, center (probability from the window in which the frame is farthest from an edge)."""
    N = feats.shape[0]
    starts = list(range(0, N, stride))
    # drop trailing windows entirely covered by the previous one
    starts = [s for i, s in enumerate(starts) if i == 0 or starts[i - 1] + window < N]
    psum = np.zeros(N, np.float64)
    cnt = np.zeros(N, np.int32)
    pmax = np.zeros(N, np.float32)
    pcen = np.zeros(N, np.float32)
    dcen = np.full(N, -1, np.int32)
    empty = torch.tensor([], dtype=torch.long)       # empty text prefix: spotting only
    for b in range(0, len(starts), bs):
        ss = starts[b:b + bs]
        fl = [feats[s:s + window].float().to(device) for s in ss]
        res = model.spot_batch(fl, [empty] * len(fl), device)
        for s, r in zip(ss, res):
            p = torch.softmax(r[0].float(), dim=-1)[:, 1].cpu().numpy()
            T = len(p)
            sl = slice(s, s + T)
            psum[sl] += p
            cnt[sl] += 1
            pmax[sl] = np.maximum(pmax[sl], p)
            d = np.minimum(np.arange(T), T - 1 - np.arange(T)).astype(np.int32)
            better = d > dcen[sl]
            pcen[sl] = np.where(better, p, pcen[sl])
            dcen[sl] = np.where(better, d, dcen[sl])
    return (psum / np.maximum(cnt, 1)).astype(np.float32), pmax, pcen


# --------------------------------------------------------------------------------------------- #
# probabilities -> peaks -> point segments   (pure numpy, no GPU)
# --------------------------------------------------------------------------------------------- #
def peaks_of(prob, thresh, window=2):
    """Frames where prob > thresh and prob is the maximum of its +-window neighbourhood; candidates
    closer than `window` frames are merged (the most probable one is kept)."""
    prob = np.asarray(prob)
    if prob.size == 0:
        return np.zeros(0, dtype=np.int64)
    # running max over 2*window+1 frames, edges replicated (= scipy maximum_filter1d(mode="nearest"))
    local_max = np.lib.stride_tricks.sliding_window_view(np.pad(prob, window, mode="edge"), 2 * window + 1).max(-1)
    cand = np.flatnonzero((prob > thresh) & (prob >= local_max))
    out = []
    for p in cand:
        if out and p - out[-1] <= window:
            if prob[p] > prob[out[-1]]:
                out[-1] = p
        else:
            out.append(p)
    return np.array(out, dtype=np.int64)


def segments(peaks, f0, merge_gap, min_peaks=1, pad_start=5, pad_end=15):
    """Group peaks separated by <= merge_gap frames -> [(frame_start, frame_end)], shifted by f0
    (absolute index of prob[0]) and padded."""
    if len(peaks) == 0:
        return []
    cut = np.flatnonzero(np.diff(peaks) > merge_gap)
    st = np.r_[0, cut + 1]
    en = np.r_[cut, len(peaks) - 1]
    return [(max(f0, f0 + int(peaks[a]) - pad_start), f0 + int(peaks[b]) + pad_end)
            for a, b in zip(st, en) if b - a + 1 >= min_peaks]


def merge_near(segs, pad_merge_gap):
    """Second merge pass, run AFTER padding (unlike `merge_gap` in `segments()`, which only looks at
    raw peaks). Two consecutive padded segments can end up only a few frames apart even when their
    raw-peak gap was just over `merge_gap`, since each one's own `pad_end`/`pad_start` closes most of
    a borderline-failed gap, looking like one continuous point while counted as two. Merges any two
    consecutive segments whose padded gap is <= `pad_merge_gap` frames; a no-op when 0. Only ever
    merges (never splits), so it cannot remove a detected point or lower recall."""
    if not segs or pad_merge_gap <= 0:
        return segs
    out = [segs[0]]
    for s, e in segs[1:]:
        if s - out[-1][1] <= pad_merge_gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def relax_tail(prob, segs, hp):
    """Extend each segment's end with sub-threshold peaks (prob > hp['t_low']) chained within
    hp['relax_window'] frames of the segment's last hp['thresh']-peak (recovers a rally's final
    shot(s) when they are read with lower confidence than the main detection threshold). Never
    reaches into the next segment (capped at its start minus pad_start+pad_end), so this can only
    recover shots, never merge two points. No-op when there is no such low-confidence peak."""
    if not segs:
        return segs
    low = peaks_of(prob, hp["t_low"])
    out = []
    for i, (s, e) in enumerate(segs):
        limit = (segs[i + 1][0] - hp["pad_start"] - hp["pad_end"]) if i + 1 < len(segs) else len(prob)
        nb = e - hp["pad_end"]  # last `thresh`-peak this segment was padded from
        while True:
            j = np.searchsorted(low, nb + 1)
            cand = [int(x) for x in low[j:j + 50] if x - nb <= hp["relax_window"] and x <= limit]
            if not cand:
                break
            nb = cand[0]
        out.append((s, max(e, min(len(prob) - 1, nb + hp["pad_low"]))))
    return out


def probs_to_segments(prob, n_frames, fps, hp=DEFAULT_HP, video=None):
    """Per-frame shot probability of the whole video -> the segments.json dictionary."""
    pk = peaks_of(prob, hp["thresh"])
    segs = segments(pk, 0, hp["merge_gap"], hp["min_peaks"], hp["pad_start"], hp["pad_end"])
    segs = [(int(s), int(min(e, n_frames - 1))) for s, e in segs]
    segs = merge_near(segs, hp["pad_merge_gap"])
    segs = relax_tail(prob, segs, hp)
    return {"video": video, "fps": fps, "n_frames": int(n_frames), "hp": dict(hp), "n_peaks": int(len(pk)),
            "segments": [{"idx": i, "frame_start": s, "frame_end": e,
                          "t_start": round(s / fps, 2), "t_end": round(e / fps, 2),
                          "n_peaks": int(((pk >= s) & (pk <= e)).sum())} for i, (s, e) in enumerate(segs)],
            "peaks": pk.tolist()}


def segment_video(video, out_dir, device="cuda:0", encoder_ckpt=DEFAULT_ENCODER, heads_ckpt=DEFAULT_HEADS,
                  hp=DEFAULT_HP, bs=8):
    """Full segmentation stage. Writes <out_dir>/segments.json (+ cache/) and returns
    (segments dict, path of the per-frame feature cache). Skips the model entirely if the
    probabilities are already cached."""
    cache = os.path.join(out_dir, "cache")
    os.makedirs(cache, exist_ok=True)
    feat_path = os.path.join(cache, "feats_all_fp16.npy")
    prob_path = os.path.join(cache, "spot_probs.npz")
    fps = video_fps(video)
    if os.path.exists(prob_path) and os.path.exists(feat_path):
        z = np.load(prob_path)
        probs = {k: z[k] for k in ("mean", "max", "center")}
        print(f"[segment] reusing cached probabilities {prob_path}", flush=True)
    else:
        encoder, model = load_model(device, encoder_ckpt, heads_ckpt)
        feats = encode_video(encoder, video, device, feat_path)
        t0 = time.time()
        pmean, pmax, pcen = run_config(model, feats, hp["window"], hp["stride"], device, bs=bs)
        print(f"[segment] sliding windows w{hp['window']} s{hp['stride']} in {time.time() - t0:.0f}s", flush=True)
        probs = {"mean": pmean, "max": pmax, "center": pcen}
        np.savez_compressed(prob_path, **probs)
        del encoder, model, feats
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    prob = probs[hp["agg"]]
    out = probs_to_segments(prob, len(prob), fps, hp, video=video)
    out["encoder_ckpt"], out["heads_ckpt"] = encoder_ckpt, heads_ckpt
    json.dump(out, open(os.path.join(out_dir, "segments.json"), "w"), indent=1)
    if out["segments"]:
        d = np.array([s["frame_end"] - s["frame_start"] for s in out["segments"]]) / fps
        print(f"[segment] {len(d)} points ; median {np.median(d):.1f}s, min {d.min():.1f}s, max {d.max():.1f}s ; "
              f"{out['n_peaks']} peaks", flush=True)
    else:
        print("[segment] no point detected", flush=True)
    return out, feat_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--encoder_ckpt", default=DEFAULT_ENCODER)
    ap.add_argument("--heads_ckpt", default=DEFAULT_HEADS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bs", type=int, default=8, help="windows per forward pass")
    for k, v in DEFAULT_HP.items():
        ap.add_argument(f"--{k}", type=type(v), default=v, **({"choices": ["mean", "max", "center"]} if k == "agg" else {}))
    a = ap.parse_args()
    hp = {k: getattr(a, k) for k in DEFAULT_HP}
    segment_video(a.video, a.out_dir, a.device, a.encoder_ckpt, a.heads_ckpt, hp, a.bs)


if __name__ == "__main__":
    main()
