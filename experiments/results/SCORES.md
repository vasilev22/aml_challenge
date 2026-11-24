# Scores

**Local** = PCK@0.10 on all 2,495 train queries. Trained heads are scored out-of-fold (nested, image-disjoint 5-fold).
**Public** = Kaggle public leaderboard: 202 of the 577 test queries, so 1 query = 0.495 points and the noise is about ±3.4 points.
The private leaderboard uses the other ~375 queries. With 12× more queries, the local score is the more reliable guide.

## Submissions

| File | Pipeline | Local | Public |
|---|---|---|---|
| `early_fusion_joint.csv` | early fusion + joint ViT-L/RADIO head in the coarse vote | **0.6477** | not submitted |
| `early_fusion_DR.csv` | coarse vote DINOv2 + RADIO, refinement ViT-B/ViT-L/RADIO | 0.6401 | 0.5792 (117) |
| `rerank_joint.csv` | learned re-ranker + pair-level joint matching (**worse, do not submit**) | 0.6325 | – |
| `dinov3_vote_refineBL_recipe.csv` | best DINOv2 pipeline + DINOv3-L head in the coarse vote | 0.6261 | ≈0.58 |
| `confvote_D_R.csv` | per-query confidence vote between the DINOv2 and RADIO pipelines | 0.6236 | – |
| `radio_pipeline.csv` | C-RADIOv4-H only (head + raw, RADIO refinement) | 0.6152 | 0.5792 (117) |
| `fused_vote_refineBL_recipe.csv` | DINOv2 best: ViT-B + head + fused SD head, refinement B/L (`run_best_pipeline.py`) | 0.6108 | **0.5941 (120)** |
| `final_head_refineBL.csv` | head vote + refinement B/L | 0.6112 | 0.5891 (119) |
| `fused_vote_rawrefine.csv` | | 0.6176 | 0.5792 (117) |
| `step1_refine_head.csv` | | 0.6253 | 0.5693 (115) |
| `final_head_vote.csv` | | 0.6180 | 0.5644 (114) |
| `dinov2_vitb14_geo_zoom_lam0.0.csv` | zoom / geometric matching | | 0.5000 (101) |
| `dinov2_top1_…csv` / `dinov2_top2_…csv` | DINOv2 parameter sweep | | 0.4158 / 0.4059 |

The local scores of the older head-based files (`step1_*`, `final_head_*`, `fused_vote_rawrefine`) come from earlier evaluation setups. Don't compare them directly with the newer rows.

**Final picks:** `early_fusion_joint.csv` (best local), plus `fused_vote_refineBL_recipe.csv` (best public) as a hedge.

## Experiments (local, train)

| Experiment | Result | Script / log |
|---|---|---|
| C-RADIOv4-H raw 800 / 1024 px | 0.534 / 0.565 (ViT-L raw 0.576) | `zoom_pipeline.py`, `log_radio_train_*.txt` |
| RADIO head (1024) | 0.592 OOF | `log_head_radio1024.txt` |
| DINOv2 ViT-L head | 0.607 OOF | `log_head_conv_nested.txt` |
| **Joint ViT-L + RADIO head** | **0.610 OOF** (raw concatenated 0.591) | `merge_features.py`, `log_head_joint_vitlR.txt` |
| Confidence vote D vs R | 0.6236 (oracle 0.717, confidence AUC 0.60–0.65) | `confidence_vote.py` |
| Early fusion | 0.6401 (p = 0.0001 vs 0.6108) | `early_fusion.py`, `log_early_fusion.txt` |
| Early fusion + joint head | 0.6477 (p = 0.10 vs 0.6401) | `early_fusion_joint.py`, `log_early_fusion_joint.txt` |
| Re-ranker / joint matching | 0.632 (worse); switch-only +0.4 (p ≥ 0.14) | `rerank.py` |
| Left/right (mirrored-source) test | oracle 0.611 vs 0.576 raw, but orientation undetectable (AUC ≈ 0.5), no gain | `flip_test.py`, `eval_lr.py`, `log_eval_lr.txt` |

Error analysis (early fusion): 64.0% correct, 15.3% near misses, 20.7% far misses.
7.3% of queries land on another keypoint, usually the left/right counterpart.
The correct point is among the top 3 peaks for 77% of queries and among the top 5 for 83%.

## Reproducing `early_fusion_joint.csv`

Run each command for both `train` and `test`. `C=s0.25_t0.15_m0.25_rect`.

```
python experiments/run_best_pipeline.py      # DINOv2 maps, heads, refinement (fused_vote_refineBL_recipe)
python experiments/zoom_pipeline.py --split $s --backbone cradio_v4_h --res 1024 --save_features
python experiments/train_head.py --nested --tag radio1024_nested --features cache/features/train_cradio_v4_h_1024_fp16_$C.pt
python experiments/early_fusion.py                                   # -> early_fusion_DR.csv
python experiments/merge_features.py --main cache/features/${s}_dinov2_vitl14_hf_798_fp16_$C.pt \
    --extra cache/features/${s}_cradio_v4_h_1024_fp16_$C.pt --out cache/features/${s}_vitlR_$C.npy
python experiments/train_head.py --nested --tag joint_vitlR_nested --features cache/features/train_vitlR_$C.npy
python experiments/early_fusion_joint.py                             # -> early_fusion_joint.csv
```

C-RADIOv4-H (`nvidia/C-RADIOv4-H`, NVIDIA Open Model License) needs `transformers`, `timm`, `einops` and `open_clip_torch`.
