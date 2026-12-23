"""Shared pieces of the scoreboard reader (models, prompt, parsing). Inference only.

Three small models, all SEPARATE from the SpotCap backbone:
  * Spotter      MobileNetV3-small bbox regressor: locates the on-screen score bug in a 1280x720 frame
                 (`spotter_best.pt`, 4.1 MB). The MEDIAN box over many frames of the match is used.
  * VLM reader   Qwen/Qwen3-VL-2B-Instruct + LoRA r16 (`adapter_model.safetensors`, 25.7 MB; run
                 "crop2b_full"): reads the CROP of the score bug and transcribes the two player rows in
                 display order, one line per row: `[*]NAME;sets;games;points` (`*` = server), or NONE.
  * Server CNN   ResNet-18, crop -> serving row (`server_cnn.pt`, 44.8 MB). Cross-check only, used by
                 the per-clip reader (read_scoreboard.py), not by the continuous reader.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_OCR_DIR = os.path.join(_REPO, "weights", "ocr_scoreboard")
DEFAULT_LORA = DEFAULT_OCR_DIR                                   # adapter_config.json + adapter_model.safetensors
DEFAULT_SPOTTER = os.path.join(DEFAULT_OCR_DIR, "spotter_best.pt")
DEFAULT_SERVER_CNN = os.path.join(DEFAULT_OCR_DIR, "server_cnn.pt")

VLM_NAME = "Qwen/Qwen3-VL-2B-Instruct"
INSTRUCTION = ("Tennis TV score bug. Output one line per player row, top row first, as NAME;sets won;games in current set;"
               "points in current game. Prefix the serving player's line with *. If no score bug is visible output NONE.")
W, H = 1280, 720            # every frame is decoded at this size
IMG_SIZE = 224              # spotter input
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CNN_SIZE = (160, 512)       # server CNN input (H, W)


# ---------------------------------------------------------------- score-bug localisation ------ #
class Spotter(nn.Module):
    """MobileNetV3-small features + regression head -> (x1, y1, x2, y2) in [0, 1]."""
    def __init__(self):
        super().__init__()
        import torchvision.models as models
        backbone = models.mobilenet_v3_small(weights=None)       # weights come from the checkpoint
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        in_ch = backbone.features[-1].out_channels
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(in_ch, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.2), nn.Linear(128, 4), nn.Sigmoid())

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


@torch.no_grad()
def spot_boxes(images, spotter_ckpt=DEFAULT_SPOTTER, device="cuda", bs=256):
    """PIL 1280x720 frames -> (n, 4) predicted boxes in pixels (x1, y1, x2, y2)."""
    import torchvision.transforms as TT
    tf = TT.Compose([TT.Resize((IMG_SIZE, IMG_SIZE)), TT.ToTensor(), TT.Normalize(MEAN, STD)])
    sp = Spotter().to(device).eval()
    sp.load_state_dict(torch.load(spotter_ckpt, map_location=device))
    P = []
    for k in range(0, len(images), bs):
        P.append(sp(torch.stack([tf(im) for im in images[k:k + bs]]).to(device)).cpu().numpy())
    del sp
    return np.concatenate(P) * np.array([W, H, W, H])


def median_box(boxes):
    """Median of the predicted boxes + margins (25 % of the width, 50 % of the height on each side):
    the reader was trained with random margins and tolerates a loose crop."""
    x1, y1, x2, y2 = np.median(np.asarray(boxes), 0)
    w, h = x2 - x1, y2 - y1
    return (max(0, int(x1 - .25 * w)), max(0, int(y1 - .5 * h)), min(W, int(x2 + .25 * w)), min(H, int(y2 + .5 * h)))


# ---------------------------------------------------------------- VLM reader ------------------ #
def make_prompt(processor):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION}]}]
    return processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def load_vlm(lora=DEFAULT_LORA, device="cuda"):
    """-> (model with the LoRA merged, processor, prompt)."""
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from peft import PeftModel
    proc = Qwen3VLProcessor.from_pretrained(VLM_NAME)
    proc.tokenizer.padding_side = "left"
    base = Qwen3VLForConditionalGeneration.from_pretrained(VLM_NAME, dtype=torch.bfloat16).to(device)
    model = PeftModel.from_pretrained(base, lora).merge_and_unload().eval()
    return model, proc, make_prompt(proc)


@torch.no_grad()
def read_crops(model, proc, prompt, crops, scale=1.5, bs=64, device="cuda"):
    """Score-bug crops (PIL) -> raw transcriptions (str). Crops are upscaled x`scale` (training setting)."""
    raws = []
    for k in range(0, len(crops), bs):
        ims = [c.resize((int(c.width * scale), int(c.height * scale)), Image.BICUBIC) for c in crops[k:k + bs]]
        inp = proc(text=[prompt] * len(ims), images=[[im] for im in ims], return_tensors="pt", padding=True).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(**inp, max_new_tokens=48, do_sample=False)
        raws += [t.strip() for t in proc.tokenizer.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)]
    return raws


def parse_raw(raw):
    """raw transcription -> [(name, sets, games, points, is_server), (..)] (top row, bottom row), or None."""
    ls = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    if len(ls) < 2 or ls[0].upper().startswith("NONE"):
        return None
    rows = []
    for l in ls[:2]:
        srv = l.startswith("*")
        parts = l.lstrip("*").split(";")
        if len(parts) != 4:
            return None
        rows.append((parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip(), srv))
    return rows


# ---------------------------------------------------------------- server CNN ------------------ #
def server_cnn_net():
    import torchvision
    m = torchvision.models.resnet18(weights=None)                # weights come from the checkpoint
    m.fc = nn.Linear(512, 2)
    return m


@torch.no_grad()
def server_cnn_probs(crops, ckpt=DEFAULT_SERVER_CNN, device="cuda", bs=256):
    """Score-bug crops -> P(server = bottom row) per crop."""
    import torchvision.transforms as TT
    norm = TT.Normalize(MEAN, STD)
    cnn = server_cnn_net().to(device).eval()
    cnn.load_state_dict(torch.load(ckpt, map_location=device))
    pb = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(crops), bs):
            x = torch.stack([norm(TT.functional.to_tensor(c.resize((CNN_SIZE[1], CNN_SIZE[0]), Image.BILINEAR)))
                             for c in crops[k:k + bs]]).to(device)
            pb += torch.softmax(cnn(x).float(), 1)[:, 1].tolist()
    del cnn
    return pb


def to_pil(batch):
    """decord batch -> list of PIL images, whatever decord bridge is active (the spotcap package
    switches decord to its torch bridge on import)."""
    arr = batch.asnumpy() if hasattr(batch, "asnumpy") else (batch.cpu().numpy() if hasattr(batch, "cpu") else np.asarray(batch))
    return [Image.fromarray(f) for f in arr]


def dump_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]
