#!/usr/bin/env python3
"""Sequential, match-by-match evaluation with generated history (S_t) and optional long-term
stats (L_t) rebuilt point by point from the model's OWN previous predictions (no oracle).

The implementation lives in `spotcap/eval_dynmem_full.py` (`run_dynmem` is also used by
`train_curriculum_te_qa.py --dyn_eval`). Run `--help` for all options
(--hist {pred,gt}, --stats {pred,none,gt}, --num_beams, --temporal_rope, --n_matches, ...).
"""
# --- SpotCap release: make the `spotcap` package importable without installing it.
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)

from spotcap.eval_dynmem_full import main

if __name__ == "__main__":
    main()
