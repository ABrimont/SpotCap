"""
Frame-based dataset, WINDOW mode (variant A2): each training sample is a fixed-size window
of clip_len frames at FULL resolution, decoded on the fly from mp4 with decord. Long rallies
are split into several overlapping windows (each a separate sample); the LAST window is
anchored to the end ([N-clip_len:N]) so it is always full length (option b). Short rallies
(<= clip_len) are one window, padded. No linspace compression -> no lost frames.

Events are remapped per window (event frame -> position within the window), then dilated.

Yields:
    frame        (clip_len, 3, 224, 224) float, ImageNet-normalised
    coarse_label (clip_len,) int
    fine_label   (clip_len, C) float
    coarse_mask  (clip_len,) float   (1 on real frames, 0 on padding)
    kept_idxs    (clip_len,) int     (original frame index per position; -1 on padding)
    idx          int  (clip index, for the metric)
    video        str
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset

import decord
decord.bridge.set_bridge("torch")

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_label(label):
    return [t for t in label.split("_") if t and t != "-"]


def build_element_vocab(train_json, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    with open(train_json) as f:
        clips = json.load(f)
    toks = set()
    for clip in clips:
        for ev in clip.get("events", []):
            toks.update(parse_label(ev["label"]))
    vocab = {t: i for i, t in enumerate(sorted(toks))}
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(vocab, f)
    return vocab


def native_indices(num_frames, stride):
    return list(range(0, num_frames, stride))


def window_starts(n_kept, clip_len, overlap):
    """Start positions (in the kept-index axis) of clip_len windows; last anchored to end."""
    if n_kept <= clip_len:
        return [0]
    step = max(1, clip_len - overlap)
    starts = list(range(0, n_kept - clip_len + 1, step))
    if starts[-1] != n_kept - clip_len:          # option b: last window anchored to the end
        starts.append(n_kept - clip_len)
    return starts


class FramesTennisDataset(Dataset):
    def __init__(self, json_path, clips_root, vocab, crop_dim=224, clip_len=256,
                 stride=1, overlap=None, dilate_len=2, max_frames=None, uint8_out=False):
        self.uint8_out = uint8_out   # True : frames uint8 (normalisation faite sur GPU)
        with open(json_path) as f:
            raw = [c for c in json.load(f) if c.get("events")]
        self.clips_root = clips_root
        self.vocab = vocab
        self.C = len(vocab)
        self.crop_dim = crop_dim
        self.clip_len = clip_len
        self.stride = stride
        self.overlap = overlap if overlap is not None else clip_len // 4
        self.dilate_len = dilate_len

        # keep clips whose mp4 exists; build the flat list of (clip_idx, win_start)
        self.clips = [c for c in raw if os.path.exists(self._mp4(c["video"]))]
        n_skip = len(raw) - len(self.clips)
        self.samples = []          # (clip_idx, win_start_in_kept_axis)
        for ci, clip in enumerate(self.clips):
            kept = native_indices(int(clip["num_frames"]), self.stride)
            for ws in window_starts(len(kept), self.clip_len, self.overlap):
                self.samples.append((ci, ws))
        print(f"[data] {len(self.clips)} clips ({n_skip} skipped) -> "
              f"{len(self.samples)} windows (clip_len={clip_len}, overlap={self.overlap})")

    def _mp4(self, video):
        return os.path.join(self.clips_root, video + ".mp4")

    def __len__(self):
        return len(self.samples)

    def _labels(self, clip, win_ids_arr, T):
        """win_ids_arr: original frame indices of this window (length T). Remap events that
        fall in the window to their position, then dilate."""
        coarse = np.zeros(T, np.int64)
        fine = np.zeros((T, self.C), np.float32)
        lo, hi = win_ids_arr[0], win_ids_arr[-1]
        for ev in clip.get("events", []):
            f = ev["frame"]
            if f < lo or f > hi:                 # event outside this window
                continue
            p = int(np.argmin(np.abs(win_ids_arr - f)))
            hot = np.zeros(self.C, np.float32)
            for t in parse_label(ev["label"]):
                if t in self.vocab:
                    hot[self.vocab[t]] = 1.0
            for d in range(-self.dilate_len, self.dilate_len + 1):
                q = p + d
                if 0 <= q < T:
                    coarse[q] = 1
                    fine[q] = np.maximum(fine[q], hot)
        return coarse, fine

    def _decode(self, video, frame_ids):
        vr = decord.VideoReader(self._mp4(video), width=self.crop_dim, height=self.crop_dim)
        n = len(vr)
        safe = [min(int(i), n - 1) for i in frame_ids]
        if self.uint8_out:
            return vr.get_batch(safe).permute(0, 3, 1, 2).contiguous()
        fr = vr.get_batch(safe).permute(0, 3, 1, 2).float() / 255.0
        return (fr - _MEAN) / _STD

    def __getitem__(self, s):
        ci, ws = self.samples[s]
        clip = self.clips[ci]
        kept = native_indices(int(clip["num_frames"]), self.stride)
        we = min(ws + self.clip_len, len(kept))
        win_ids = kept[ws:we]                    # original frame indices for this window
        win_arr = np.asarray(win_ids)
        T = len(win_ids)

        try:
            frames = self._decode(clip["video"], win_ids)      # (T,3,H,W)
        except Exception:
            return self.__getitem__((s + 1) % len(self.samples))

        coarse, fine = self._labels(clip, win_arr, T)

        L = self.clip_len
        if T < L:                                # short window -> pad
            pad = L - T
            frames = torch.cat([frames, frames.new_zeros(pad, 3, self.crop_dim,
                                                         self.crop_dim)], 0)
            coarse = np.concatenate([coarse, np.zeros(pad, np.int64)])
            fine = np.concatenate([fine, np.zeros((pad, self.C), np.float32)], 0)
            mask = np.concatenate([np.ones(T, np.float32), np.zeros(pad, np.float32)])
            kept_pad = np.concatenate([win_arr, -np.ones(pad, np.int64)]).astype(np.int64)
        else:
            frames = frames[:L]
            coarse, fine = coarse[:L], fine[:L]
            mask = np.ones(L, np.float32)
            kept_pad = win_arr[:L].astype(np.int64)

        return {
            "frame": frames,
            "coarse_label": torch.from_numpy(coarse),
            "fine_label": torch.from_numpy(fine),
            "coarse_mask": torch.from_numpy(mask),
            "kept_idxs": torch.from_numpy(kept_pad),
            "idx": ci,
            "video": clip["video"],
        }