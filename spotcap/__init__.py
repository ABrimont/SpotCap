"""SpotCap: joint shot spotting + commentary generation for tennis rallies.

Core modules (all importable as `spotcap.<module>`):
  model_qwen              UnifiedTennisModel  (Qwen3-4B-Base + LoRA, visual projector, coarse + group heads)
  group_heads             per-axis spotting heads, group loss, long-term stats aggregation
  bidir_attn              bidirectional (prefix-LM) attention mask over the visual token block
  dataset_tennis_caption  TennisFeatureCaptionDataset  (pre-extracted per-frame features -> model inputs)
  dataset_frames_tennis   FramesTennisDataset          (raw mp4 windows, used by pretrain_e2e)
  text_modes              prompt / history (S_t) / long-term stats (L_t) text construction
  qa_from_spot, window_qa deterministic Q&A pairs derived from spotting labels
  eval_tennis             run_eval: batched spotting + captioning evaluation, caption metrics
  f3set_metrics           F3Set / UMEG-Net Edit score and event-wise F1 (verified re-implementation)
  pretrain_e2e            FrameEncoder (DINOv2 ViT-S/14 + AttnPool) and the end-to-end pre-training loop
  eval_dynmem_full        sequential evaluation with generated history / stats
"""
