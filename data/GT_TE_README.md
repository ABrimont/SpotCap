# GT_TE_train.json / GT_TE_test.json : TennisVL avec spotting corrigé

**Mise à jour 14/10 (soir), Ruud–Alcaraz USO 2022 (218 clips test) réintégrés après re-synchronisation.** Diagnostic : les
indices de frames du nom des clips de ce match sont en unités 29.0 fps alors que la vidéo est à 29.97 ; les mp4 d'origine
avaient donc été découpés au mauvais moment du match (`start/29.0`, jusqu'à 6 min de décalage en fin de match) et les events TE
portaient l'offset `start × (29.97/29 − 1)`. Vérifié par corrélation audio et appariement vidéo image par image, puis par le
détecteur audio (frappes à `start/29.97` coïncidant avec les frames TE corrigées). Correctif : les 218 clips ont été
**re-découpés depuis la vidéo source** au bon endroit (`data/output_clips/`, originaux conservés dans
`data/output_clips_ruud_wrongcut/`), les frames TE corrigées (`f_vrai = f_TE − round(start × 0.03345)`, champ
`spot_info.te_frame_offset`), puis les règles habituelles appliquées (audio : 82 % d'accord de comptage avec TE sur les clips
same_count, comme les autres matchs). Plus aucun event hors bornes dans le test (4 836 clips).

Même structure que `train_clean.json` / `test_clean.json` (toutes les métadonnées TE, `caption`, `live_stats`, `meta_prompt`…
conservées à l'identique), avec `events` remplacés selon les règles ci-dessous et deux champs ajoutés par clip :

- `spot_source` : origine du spotting retenu
  - `f3set` (règle 1) : le clip existe dans F3Set-Tennis (même match, même vidéo source, recouvrement ≥ 50 %) → events humains F3Set
    (frames rebasées sur le clip TE : `frame = start_f3set + frame_f3set − start_te`, labels et outcomes F3Set).
  - `audio_mcp` (règle 2) : audio source disponible et nombre de frappes audio == nombre de coups MCP → labels MCP (dans l'ordre) +
    timing audio converti en frame : `frame = round((start/fps + t_audio − lag_match) · fps) − start`.
  - `audio_mcp_fault_return`, règle 2 bis (convention validée) : MCP = 1 coup (service faute) et audio = 2 frappes (service + renvoi
    audible de la balle fautée par le relanceur) → 1 event MCP au timing de la 1re frappe audio.
  - `te_mcp` (règle 3a) : pas de F3Set, pas d'audio concluant, mais nombre TE == nombre MCP → frames TE + attributs MCP
    (identique à `*_clean_mcp.json`).
  - `te` (règle 3b) : events TE d'origine inchangés (pas de MCP, ou désaccord de comptage non résolu, ou pas d'audio source).
- `spot_info` : `n_te`, `n_mcp`, `mcp_timestamps_source`, et selon le cas `n_audio`, `lag_s`, `audio_peak_prob_min`
  (confiance : proba minimale des pics retenus), `f3set_clip`, `f3set_split`, `f3set_events_outside_clip` (coups F3Set tombant hors
  des frames du clip TE → clip TE tronqué), `overlap_frames`.
- `point_outcome` : remplacé par celui de MCP quand MCP est utilisé.

## Répartition

| split | clips | f3set | audio_mcp | audio_mcp_fault_return | te_mcp | te | events modifiés vs TE |
|---|---|---|---|---|---|---|---|
| train | 35 480 | 5 291 (14.9 %) | 5 799 (16.3 %) | 415 (1.2 %) | 20 309 (57.2 %) | 3 666 (10.3 %) | 19 279 (54.3 %) |
| test | 4 836 | 456 (9.4 %) | 1 053 (21.8 %) | 60 (1.2 %) | 2 714 (56.1 %) | 553 (11.4 %) | 2 676 (55.3 %) |

Changements du **nombre** de coups par rapport à TE (train / test) : audio_mcp +292 / +61 clips avec plus de coups, −108 / −23 avec moins ;
f3set +260 / +28 et −292 / −38. Les clips `te_mcp` et `te` gardent le nombre TE.

## Détecteur audio utilisé (règle 2)

- `audio_hit/ckpt_f3_all_mamba/best.pt` : log-mel 64 bandes / 10 ms → CNN 2D → convs 1D dilatées → **Mamba bidirectionnel** → proba de
  frappe par 10 ms ; entraîné sur **tout F3Set-Tennis** (train + val + test, 11 271 clips, 41 745 coups annotés humainement, fps réel
  ffprobe car F3Set stocke des fps tronqués), audio 16 kHz extrait des vidéos sources `Tennis_Seg/F3Tennis/videos`.
- Décodage : maxima locaux > 0.7 (seuil calibré sur les 1 200 clips train en désaccord TE/MCP, jamais vus), NMS 250 ms, aucun N imposé.
- Lag acoustique ↔ frame estimé **par match** (37–164 ms selon le broadcast) : `audio_hit/lags.json`.
- Audio source disponible pour 58 matchs TennisVL synchronisés (12 374 clips) ; pour les autres matchs les mp4 `output_clips` ont un
  audio tronqué (58–70 % de la durée) et décalé (−0.3/−0.5 s) → règle 2 impossible → règle 3.

## Scores du détecteur sur le test TennisVL couvert (1 564 clips, GT = nombre de coups MCP, N non imposé)

| modèle | exact ajusté* | exact | exact ou +1 | same_count (1343) ajusté | mismatch (221) ajusté |
|---|---|---|---|---|---|
| **final : Mamba, tout F3Set** (utilisé ici) | **86.3 %** | 82.7 % | 90.0 % | 93.2 % | 43.9 % |
| Mamba, F3Set hors matchs test (évaluation propre) | 87.1 % | 84.9 % | 90.7 % | 93.6 % | 47.5 % |
| GRU, F3Set hors matchs test | 86.3 % | 81.0 % | 91.7 % | 93.5 % | 43.0 % |
| GRU, labels TE same_count (v1) | 85.0 % | 84.4 % | 87.5 % | 91.9 % | 43.4 % |
| GRU, union F3Set + TE | 85.0 % | 84.1 % | 87.1 % | 91.4 % | 46.2 % |

\* exact ajusté = count audio == count MCP, ou MCP = 1 (service faute) et audio = 2 (renvoi audible de la balle fautée, vérifié à l'écoute).
Précision temporelle (clips same_count, référence frames TE après lag) : P 0.97 / R 0.98 à ±2.5 frames, 81 % des coups à ±1 frame, 98 % à ±2.
Le modèle final a vu les clips F3Set des 5 matchs test pendant l'entraînement (ces clips reçoivent de toute façon la règle 1) ; la ligne
« hors matchs test » est l'évaluation propre.

## Limites connues

- Sous-ensemble « mismatch » (TE ≠ MCP) : plafond structurel bien < 100 %, clips tronqués par TE (coups après la fin du clip), fautes de
  1er service incluses dans des clips de 2e service, appariements MCP ↔ clip douteux (ex. 22 coups MCP pour un clip de 15.9 s). Sur ces
  clips l'audio concorde aussi souvent avec TE qu'avec MCP.
- Ruud–Alcaraz USO 2022 : clips re-découpés et frames TE corrigées (voir en tête) ; plus aucun event hors bornes.
- 286 clips (258 train, 28 test) absents de `output_clips/` ont été récupérés depuis l'archive Drive `output_clips.zip` (14/10).
- 107 clips train / 19 test `f3set` ont des coups F3Set hors des frames du clip TE (clip TE tronqué) : seuls les coups dans le clip sont gardés
  (`f3set_events_outside_clip` > 0).
- Reproduction : `audio_hit/build_gt_te.py --ckpt ckpt_f3_all_mamba/best.pt --thr 0.7` (interpréteur `mamba_env2`), prédictions audio
  en cache dans `audio_hit/audio_hits_final.json`.
