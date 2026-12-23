#!/usr/bin/env python3
"""Entry point for the end-to-end pre-training (frames -> DINOv2 ViT-S -> AttnPool -> Qwen3-4B LoRA).

The implementation lives in `spotcap/pretrain_e2e.py` (it is also imported as a library by the
feature-extraction and analysis scripts, for `FrameEncoder`/`AttnPool`). This wrapper only
makes the package importable and forwards the command line. Run `--help` for all options.

Example (the `pt_4c` stage-1 pre-training; see the README for the full command):
  python scripts/train/pretrain_e2e.py \
      --train_json data/GT_TE_train_corrected.json --test_json data/GT_TE_test_corrected.json \
      --clips_root <clips dir> --num_epochs 5 --windows_per_epoch 24000 --save_dir runs/pt_4c
"""
# --- SpotCap release: make the `spotcap` package importable without installing it.
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)

from spotcap.pretrain_e2e import main

if __name__ == "__main__":
    main()
