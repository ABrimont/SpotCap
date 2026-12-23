#!/bin/bash
# Installs the Python dependencies and downloads the released weights and annotations.
# Usage: bash setup.sh        (set HF_TOKEN first if the Hugging Face repositories are private)
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt
hf download AntBri/SpotCap --local-dir weights
hf download AntBri/SpotCap-GT-TE --repo-type dataset --local-dir data --include "GT_TE_*_corrected.json"
echo "Done: weights/ and data/ are ready. Videos are not included (see README, Data)."
