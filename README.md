# SpotCap

We propose SpotCap, the first single model that jointly performs **frame-level shot spotting**, with
fine-grained shot attributes, and **commentary generation** for broadcast tennis. Given the frames of
a point, SpotCap produces both in one inference: it localises every shot with its attributes (side,
court position, shot type, hand, technique, direction, outcome) and writes a short commentary of the
point, conditioned on the score, the commentary of the previous points and running player
statistics.

We also provide a full pipeline that processes a complete match video: point segmentation based on
the shot spotter, an OCR module that reads the scoreboard, then spotting and commentary point by
point.

This repository contains the model, its two training stages, the evaluation scripts and the full
pipeline (`full_inference.py`).

## Demo

![SpotCap demo](docs/demo_SpotCap.gif)

## Architecture

![SpotCap architecture](docs/architecture.jpg)

A DINOv2 ViT-S/14 backbone followed by an adapter gives one visual token per frame. Qwen3-4B with
LoRA reads the visual tokens and a text prompt; two heads on its hidden states spot the shots
(spotting heads and losses follow F3Set [1]) while the language head writes the commentary. The
prompt holds the match and point metadata, the last 4 generated commentaries (short-term memory
`S_t`) and statistics accumulated over the match from the predicted shots (long-term memory `L_t`):
what the model predicts for a point updates the match state used for the next one.

## Data

The clips, commentaries and metadata are those of the **TennisVL** benchmark released with
TennisExpert [2]: 35 480 training and 4 836 test rallies. **Videos are not distributed here; they can
be downloaded from the TennisExpert repository**: https://github.com/LZYAndy/TennisExpert. Clips
are expected as `<video>.mp4`, named after the `video` field of the annotations.

The event annotations released with TennisVL are predictions of the TennisExpert event spotter. We
distribute **corrected event annotations**, built per rally with the following priority
(`spot_source` field):

| rule | `spot_source` | events | test rallies |
|---|---|---|---|
| 1 | `f3set` | human F3Set labels [1], when the rally belongs to F3Set-Tennis | 9.4 % |
| 2 | `audio_mcp`, `audio_mcp_fault_return` | Match Charting Project [3] shot labels, timed by an audio hit detector, when the number of detected hits matches the number of charted shots | 23.0 % |
| 3 | `te_mcp` | TennisExpert timestamps with MCP labels, when both shot counts agree | 56.1 % |
| 4 | `te` | TennisExpert metadata otherwise | 11.4 % |

Files: `GT_TE_train_corrected.json` and `GT_TE_test_corrected.json`. Per rally: the frame-level
shot events (`events`), the commentary (`caption`), the match context (`meta_prompt`), live
statistics and the provenance of the events (`spot_source`, `spot_info`). `data/GT_TE_README.md`
details the rules. The corrected annotations are released under the license of the Match Charting
Project (CC BY-NC-SA 4.0).

## Setup

```bash
bash setup.sh
```

installs the requirements and downloads the weights (4.3 GB, https://huggingface.co/AntBri/SpotCap)
into `weights/` and the annotations (https://huggingface.co/datasets/AntBri/SpotCap-GT-TE) into
`data/`. `weights/pt_4c` is the stage-1 model, `weights/ft_pt_spot_longmem` the full SpotCap model,
`weights/ocr_scoreboard` the scoreboard reader. Base models (Qwen3-4B, Qwen3-VL-2B, DINOv2) are
downloaded on first use. See `weights/MANIFEST.json` for the provenance and metrics of every file.

## Stage 1: pre-training (`pt_4c`)

`scripts/train/pretrain_e2e.py` trains everything end to end from decoded frames: the visual
backbone, the adapter, the LoRA weights and the spotting heads, on question / answer pairs generated
from the event annotations, over sliding windows of 256 frames.

The Q&A pairs are deterministic templates over a window's `events`, with no player names, score or
frame numbers (`spotcap/window_qa.py`), drawn from 7 categories: `count` (how many shots), `serve`
(is there a serve, who serves), `end` (how the rally ends in this window: winner / forced / unforced
error, who wins the point), `describe` (describe the first/last/one other shot), `player_count` (shots
per side), `sequence` (list every shot in order, windows of <= 6 shots only) and `presence` (yes/no
questions: volley, smash, slice, drop shot, lob, net approach, forehand, backhand, return).

```bash
python scripts/train/pretrain_e2e.py \
    --train_json data/GT_TE_train_corrected.json --test_json data/GT_TE_test_corrected.json --clips_root <clips dir> \
    --pool_dim 2560 --proj mlp --pool_extra_layers 4 --clip_len 256 --overlap 64 \
    --p_caption 1.0 --cap_prob 1.0 --text_mode prompt_minimal \
    --num_epochs 5 --windows_per_epoch 24000 --save_dir runs/pt_4c
```

Result: `weights/pt_4c/`. Its `encoder.pt` is the frame encoder used everywhere else in this
repository (feature extraction, stage 2, point segmentation); its LoRA and heads initialise stage 2.

## Stage 2: fine-tuning (`ft_pt_spot_longmem`)

`scripts/train/train_curriculum_te_qa.py` freezes the visual backbone and the adapter, and trains
the LoRA weights and the spotting heads on spotting and commentary, on **cached features** (see
"Feature extraction" below), with the full prompt: point metadata, the 4 previous commentaries and
the cumulative match statistics.

```bash
python scripts/train/train_curriculum_te_qa.py \
    --te_train_json data/GT_TE_train_corrected.json --te_test_json data/GT_TE_test_corrected.json \
    --te_feat_cache feat_cache --vis_dim 2560 --dino_backbone dinov2_vits14 \
    --init_from weights/pt_4c --lora_r 256 --lora_alpha 512 --temporal_rope --grad_checkpoint \
    --te_qa_warmup_epochs 0 --num_epochs 6 --lr 1e-4 --lr_schedule cosine --lr_min 1e-5 \
    --text_mode prompt_meta_memory_short_long --memory_turns 4 \
    --eval_batch_size 2 --save_dir runs/long
```

Result: `weights/ft_pt_spot_longmem/`, the full SpotCap model (V_t + R_t + S_t + L_t). The commands
of both stages are reconstructed from the launch scripts and log headers, not from a saved argument
file.

## Evaluation

### 1. Feature extraction (once)

Stage 2 and the evaluation read one `(T, 2560)` tensor per clip, computed with the stage-1 encoder:

```bash
python scripts/features/extract_pretrained_e2e_features.py \
    --json_paths data/GT_TE_test_corrected.json \
    --clips_root <clips dir> --encoder_ckpt weights/pt_4c/encoder.pt --out_dir feat_cache
```

Add `data/GT_TE_train_corrected.json` to `--json_paths` to train. About 1 MB per clip (5 GB for the
test set).

### 2. Scores on the test set

```bash
python scripts/eval/eval_long_mode.py --test_json data/GT_TE_test_corrected.json --train_json data/GT_TE_train_corrected.json \
    --feat_cache feat_cache --out long.json --num_beams 5 --winner_rules      # [--shard 0/2] to split over GPUs
python scripts/eval/score_long_mode.py --test_json data/GT_TE_test_corrected.json --train_json data/GT_TE_train_corrected.json \
    --feat_cache feat_cache --out long_scores.json long*.json
```

Matches are processed point by point: the prompt of a point holds the score, the 4 previously
**generated** commentaries and statistics from the **predicted** shots, never ground truth. Beam
search (beam 5, length penalty 1.15). `--winner_rules` enables the two inference-time rules that
predict the point winner placed in the prompt (vote of the server's side over each service game,
clean-up of the predicted shots).

Results on the 4 836 test rallies. The first row is reproduced by the commands above with the
released weights; the other rows are reported from the paper (the weights of the variants are not
released).

| Model | Input | Edit | F1det | Win. acc. | CIDEr | METEOR | ROUGE-L | BLEU-4 |
|---|---|---|---|---|---|---|---|---|
| **SpotCap** (`ft_pt_spot_longmem`) | V_t + R_t + S_t + L_t | 78.86 | 96.1 | 83.92 | 43.89 | 32.05 | 28.71 | 7.86 |
| SpotCap, short memory only | V_t + R_t + S_t | 78.40 | 96.1 | 84.11 | 44.29 | 31.82 | 28.58 | 7.84 |
| SpotCap, no memory | V_t + R_t | 78.51 | 96.1 | 84.48 | 42.69 | 31.56 | 28.34 | 7.79 |
| SpotCap, video only | V_t | 77.90 | 95.7 | 83.05 | 20.79 | 25.42 | 22.93 | 5.14 |
| SpotCap, stage 1 only (`pt_4c`) | V_t | 79.54 | 96.2 | 85.26 | – | – | – | – |
| TennisExpert [2] | V_t + M_t + S_t + L_t | – | – | – | 43.71 | 31.54 | 29.16 | 7.98 |

V_t: video; R_t: score context and predicted point winner; S_t / L_t: short- and long-term memory;
M_t: TennisExpert's serialized spotted events. Edit: F3Set Edit score [1]; F1det: detection F1 within
2 frames; Win. acc.: accuracy of the predicted point winner. The output files hold, per rally, the
reference and generated commentaries and the predicted shots.

**Known point winners.** For a match that is already finished, the winner of each point can be
extracted (using the output of the scoreboard understanding module) and given to the model with `--oracle_winner`,
instead of the winner predicted from the spotted shots. This is the main source of headroom: CIDEr
rises from 43.89 to 49.48 (reported from the paper).

### 3. `full_inference.py`: a complete match video, no annotation (under development)

```
match.mp4 --> [1] point segmentation --> [2] score per point --> [3] SpotCap, point by point
              SpotCap shot spotter,       scoreboard OCR           prompt = OCR score + previous generated
              sliding windows             + score tracker          commentaries + stats from predicted shots
```

```bash
python full_inference.py --video match.mp4 --out_dir out/my_match \
    --p1_name "Jannik Sinner" --p2_name "Carlos Alcaraz" \
    --tournament "Italian Open" --round Final --surface clay --score_decoder global
```

`--out_dir/results.json` holds one record per point (video span, score before/after, spotted
shots, caption). Each stage is a separate module with its own docstring:

1. **Point segmentation** (`scripts/segmentation/`): the shot spotter groups detected shots into
   points, no extra weights. On 6 held-out matches: recall 97.1–99.1 %, shot-level purity
   95.0–98.1 %. A segment with no ground-truth match can be a real spotting error or a real point
   the annotation itself never captured, and the two are indistinguishable without watching the clip,
   so on 3 of the 6 matches every unmatched segment was manually reviewed: the verified
   false-positive rate is 0.0–1.1 % (93 % of unmatched segments turned out to be real, unannotated
   points, not spotting errors).
2. **Score per point** (`scripts/ocr/`): a scoreboard OCR + a tracker give each point its score
   before/after. `--score_decoder global` (`decode_global.py`) recovers from misreads far better
   than the `legacy` default and is the one used for the results below.
3. **SpotCap**: same sequential protocol as the evaluation, with the detected segments as clips and
   the OCR score in the prompt.

A coupling between stages 1 and 2 was tried and is **not** used by default
(`scripts/segmentation/couple_with_score.py`, see its docstring: effective on the match it was
tuned on, but loses real points on held-out data). Known limits: a small share of false positives
come from slow-motion replays (≈3 % in the reviewed sample) or, more rarely, a player bouncing the
ball on the racket read as a stroke; the scoreboard reader targets Grand Slam graphics; about a
quarter of real
points have no OCR-visible transition, for which `full_inference.py` falls back to a rule built
from the spotted events and the serving side (`server_anchored_winner`); on broadcasts whose score
graphic shows "AD" on only one player's row during deuce (no "40" on the other), a flickering OCR
read can insert a couple of extra, incorrect point-level score-change events within that one game,
without affecting the final set score.

## Results on an unseen match

A match outside any training/eval data, run end to end from a plain YouTube download:
**Tommy Paul vs. Carlos Alcaraz** ([US Open 2026 R4](https://www.youtube.com/watch?v=YGZurOUDjes),
243 points, the whole match up to match point), reconstructed score **Alcaraz d. Paul 6-4, 6-3, 6-4**,
matching the real result exactly on all 3 sets.

Watch it point by point with `tools/visualizer/` (own `README.md`):

```bash
python tools/visualizer/generate_data.py --results out/my_match/results.json --video /path/to/my_match.mp4 --out_dir tools/visualizer
python -m http.server 8080 --bind 127.0.0.1 --directory tools/visualizer   # localhost only
```

## References

- [1] Z. Liu, K. Jiang, M. Ma, Z. Hou, Y. Lin and J. S. Dong. F3Set: Towards analyzing fast, frequent, and fine-grained events from videos. ICLR, 2025.
- [2] Z. Liu, X. Weng, L. Hu, Z. Hou, K. Jiang, J. S. Dong and Y. Liu. TennisExpert: Towards expert-level analytical sports video understanding, 2026. https://github.com/LZYAndy/TennisExpert
- [3] J. Sackmann. The Tennis Abstract Match Charting Project. https://github.com/JeffSackmann/tennis_MatchChartingProject, 2013. CC BY-NC-SA 4.0.

