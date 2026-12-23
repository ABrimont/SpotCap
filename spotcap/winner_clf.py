"""
winner_clf.py (R2b, 23/10)
Tete "winner" legere entrainee sur les etats caches Qwen du checkpoint fige (passe de spotting),
en remplacement OPTIONNEL de la regle server_anchored_winner (eval_tennis.predict_winners_from_spot,
argument winner_clf). 3 classes : 0 = aucun vainqueur (faute de 1er service, point non conclu),
1 = le serveur gagne, 2 = le relanceur gagne. Le vainqueur reste PREDIT depuis la video (aucune GT).

Features (pool_hidden) : etats caches de la derniere couche sur le bloc visuel, pooles a partir
des pics de la tete coarse (NMS, meme decodage que decode_pred_events) :
  [h(dernier pic), h(premier pic), moy. h(+-4 frames autour du dernier pic), moy. h(dernier pic -> fin),
   h(derniere frame), moy. h(tout le clip)]  -> (6, H)
+ extras (13) : softmax result au dernier pic (4), softmax side (2), softmax type au premier pic (3),
  nb de pics, fg au dernier pic, T/100, position relative du dernier pic.
Classifieur : regression logistique multinomiale (standardisation + W, b) ou petit MLP, stocke en .pt.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from spotcap.eval_tennis import nms_peaks


def pool_hidden(vis_h, fg, peaks):
    """vis_h (T,H) float, fg (T,) numpy, peaks liste d'indices (NMS). -> (6,H) float32."""
    T = vis_h.shape[0]
    pl = peaks[-1] if peaks else int(fg.argmax())
    p0 = peaks[0] if peaks else pl
    lo, hi = max(0, pl - 4), min(T, pl + 5)
    return torch.stack([vis_h[pl], vis_h[p0], vis_h[lo:hi].mean(0), vis_h[pl:].mean(0), vis_h[-1], vis_h.mean(0)]).float()


def extras_from(fg, peaks, side_logits, type_logits, result_logits):
    """fg numpy (T,), logits (T,·) tensors -> (13,) float32."""
    T = len(fg)
    pl = peaks[-1] if peaks else int(fg.argmax())
    p0 = peaks[0] if peaks else pl
    return torch.cat([torch.softmax(result_logits[pl].float(), -1), torch.softmax(side_logits[pl].float(), -1),
                      torch.softmax(type_logits[p0].float(), -1),
                      torch.tensor([float(len(peaks)), float(fg[pl]), T / 100.0, pl / max(1, T)])])


def pred_sides(fg, peaks, side_logits):
    """(first_side, last_side) predits par la tete side aux 1er/dernier pics : 0 = near, 1 = far."""
    pl = peaks[-1] if peaks else int(fg.argmax())
    p0 = peaks[0] if peaks else pl
    return int(side_logits[p0].float().argmax()), int(side_logits[pl].float().argmax())


def features_from_spot(vis_h, coarse_logits, group_logits, nms_window=2, fg_thresh=0.5):
    """Point d'entree eval : sorties de spot_batch(return_hidden=True) -> (vecteur (6H+13,), first_side, last_side)."""
    fg = torch.softmax(coarse_logits.float(), -1)[:, 1].cpu().numpy()
    peaks = nms_peaks(fg, nms_window, fg_thresh)
    pooled = pool_hidden(vis_h.float(), fg, peaks).cpu()
    side = group_logits["side"].cpu()
    ex = extras_from(fg, peaks, side, group_logits["type"].cpu(), group_logits["result"].cpu())
    f, l = pred_sides(fg, peaks, side)
    return torch.cat([pooled.flatten(), ex]), f, l


class WinnerClf(nn.Module):
    def __init__(self, d_in, hidden=0, n_cls=3, dropout=0.0):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_in)); self.register_buffer("sd", torch.ones(d_in))
        self.net = nn.Linear(d_in, n_cls) if hidden <= 0 else nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_cls))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)

    @torch.no_grad()
    def predict(self, x):
        return int(self.forward(x.float().unsqueeze(0)).argmax(-1))


def load_winner_clf(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    clf = WinnerClf(ck["d_in"], ck.get("hidden", 0)).to(device)
    clf.load_state_dict(ck["state_dict"]); clf.eval()
    clf.meta = ck.get("meta", {})
    return clf


def class_to_name(cls, meta_prompt, first_side, last_side):
    """Classes RELATIVES au dernier frappeur predit (une regression logistique ne peut pas
    apprendre le XOR cote x resultat x serveur, verifie 23/10) : 0 -> None (point non conclu) ;
    1 -> le dernier frappeur predit gagne ; 2 -> il perd. Nom resolu comme server_anchored_winner
    (serveur = 1er pic) -> nom de famille MAJ, format du prompt."""
    mp = meta_prompt or {}
    server, p1, p2 = mp.get("server"), mp.get("p1_name"), mp.get("p2_name")
    if cls == 0 or not (server and p1 and p2 and server in (p1, p2)):
        return None
    winner_side = last_side if cls == 1 else 1 - last_side
    name = server if winner_side == first_side else (p2 if server == p1 else p1)
    return name.split()[-1].upper()


def relative_label(gt_name, meta_prompt, first_side, last_side):
    """Label d'entrainement : gt_name = gt_winner_from_events(clip) (None ou nom MAJ) -> classe 0/1/2
    relative aux cotes PREDITS (coherent avec class_to_name)."""
    if gt_name is None:
        return 0
    srv = ((meta_prompt or {}).get("server") or "").split()[-1].upper()
    winner_side = first_side if gt_name == srv else 1 - first_side
    return 1 if winner_side == last_side else 2
