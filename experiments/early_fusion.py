"""
Early fusion of DINOv2 and C-RADIOv4: one coarse vote with both model families, then refinement
windows from all three backbones (ViT-B, ViT-L, RADIO) blended into one final map.

1. Coarse vote = current best (ViT-B 0.25 + DINOv2 head 0.75 + fused head 0.5) + RADIO head
   (+ optionally raw RADIO); RADIO weights grid-searched on out-of-fold train maps.
2. refine_points.py on that coarse point: ViT-B 448, ViT-L 448, RADIO 512 (train + test).
3. Final = blend of the three window maps + coarse prior. Kept fixed from the Kaggle-proven
   recipe: B:L = 3:1, prior alpha 0.6, window r2 t0.03. Only the RADIO window weight is searched.
4. Writes submissions/early_fusion_DR.csv and experiments/results/early_fusion_summary.txt

RESULT: coarse 0.6305 -> 0.6429; final local PCK@0.10 0.6401 (vs 0.6108 for the DINOv2 pipeline,
McNemar p = 0.0001). Kaggle public 0.5792 (117/202; public LB = 202 queries, 1 query = 0.5 pt).
"""

import os
import sys
import json
import itertools
import subprocess
from math import comb

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402

C = "s0.25_t0.15_m0.25_rect"
SM = "cache/simmaps"
BASE = {f"{SM}/train_dinov2_vitb14_798_fp16_{C}.pt": 0.25,
        f"{SM}/train_head_conv_h384_o256_nested.pt": 0.75,
        f"{SM}/train_head_conv_h384_o256_nested_fused.pt": 0.5}
RADIO_HEAD = f"{SM}/train_head_radio1024_nested.pt"
RADIO_RAW = f"{SM}/train_cradio_v4_h_1024_fp16_{C}.pt"
NAME = "coarse_BHFR"
REFINERS = {"dinov2_vitb14": 448, "dinov2_vitl14_hf": 448, "cradio_v4_h": 512}
WINDOW = ("window", 2, 0.03)
ALPHA = 0.6
OUT = "experiments/results/early_fusion_summary.txt"
PREVIOUS = {"DINOv2 pipeline (Kaggle 0.594)": 0.6108, "RADIO pipeline": 0.6152, "confidence vote D/R": 0.6236}


def log(msg):
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def mcnemar(a, b):
    gain, loss = int((~a & b).sum()), int((a & ~b).sum())
    n = gain + loss
    p = 2 * sum(comb(n, k) for k in range(0, min(gain, loss) + 1)) / 2 ** n if n else 1.0
    return gain, loss, min(p, 1.0)


def refine_path(backbone, res, split="train"):
    return f"{SM}/{split}_refine_{backbone}_{res}_f0.4_{NAME}.pt"


def main():
    open(OUT, "w").close()
    q = pd.read_csv("data/train.csv")
    ids, T, S = q.id.tolist(), target_array(q), q.scale.to_numpy()

    # 1. coarse vote
    files = [*BASE, RADIO_HEAD, RADIO_RAW]
    z, g, r = load_maps(files, ids)
    ok = lambda w: errors(predict(blend(z, g, w, 0.0), r, WINDOW), T, S) < .1
    base_w = list(BASE.values())
    base_ok = ok(base_w + [0, 0])
    best = (base_ok.mean(), (0, 0), base_ok)
    for wh, wr in itertools.product([0.5, 0.75, 1.0, 1.25, 1.5], [0.0, 0.25, 0.5]):
        o = ok(base_w + [wh, wr])
        if o.mean() > best[0]:
            best = (o.mean(), (wh, wr), o)
    gain, loss, p = mcnemar(base_ok, best[2])
    log(f"1. coarse: current vote {base_ok.mean():.4f} -> with RADIO head {best[1][0]} + raw RADIO {best[1][1]}: "
        f"{best[0]:.4f} (fixed {gain}, broke {loss}, p = {p:.3f})")
    weights = base_w + list(best[1])
    members = [(f, w) for f, w in zip(files, weights) if w > 0]

    # 2. refinement windows from all three backbones on the fused coarse point
    for split in ["train", "test"]:
        for backbone, res in REFINERS.items():
            if os.path.exists(refine_path(backbone, res, split)):
                continue
            log(f"2. refining with {backbone} ({split}) ...")
            cmd = [sys.executable, "experiments/refine_points.py", "--split", split, "--backbone", backbone,
                   "--maps", *[f for f, _ in members], "--weights", *[str(w) for _, w in members],
                   "--alpha", "0.0", "--window", "2", "0.03", "--frac", "0.4", "--res", str(res), "--name", NAME]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 3. final blend: B:L fixed at 3:1 (Kaggle recipe), RADIO window weight searched, alpha fixed 0.6
    refine = [refine_path(b, res) for b, res in REFINERS.items()]
    z, g, r = load_maps(refine, ids)
    rows = []
    for wr in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
        for alpha in [0.4, 0.6, 0.8]:
            e = errors(predict(blend(z, g, [0.75, 0.25, wr], alpha), r, WINDOW), T, S)
            rows.append((wr, alpha, np.mean(e < .1), e < .1))
    log("3. final (refinement windows B 0.75 + L 0.25 + RADIO w, coarse prior alpha):")
    for wr, alpha, pck, _ in rows:
        log(f"   RADIO window {wr:<4} alpha {alpha}: {pck:.4f}{'   <- chosen alpha' if alpha == ALPHA else ''}")
    fixed = [row for row in rows if row[1] == ALPHA]
    wr, _, pck, chosen_ok = max(fixed, key=lambda row: row[2])
    no_radio_window = next(row for row in fixed if row[0] == 0.0)
    log(f"\nchosen: RADIO window weight {wr}, alpha {ALPHA}: local PCK {pck:.4f}")
    log(f"   same coarse, DINOv2 windows only: {no_radio_window[2]:.4f}")
    for name, value in PREVIOUS.items():
        log(f"   vs {name}: {value:.4f}")

    t = pd.read_csv("data/test.csv")
    tz, tg, tr = load_maps([p.replace("/train_", "/test_") for p in refine], t.id.tolist())
    P = predict(blend(tz, tg, [0.75, 0.25, wr], ALPHA), tr, WINDOW)
    out = "submissions/early_fusion_DR.csv"
    pd.DataFrame({"id": t.id, "prediction": [json.dumps([round(float(x), 2), round(float(y), 2)]) for x, y in P]}) \
        .to_csv(out, index=False)
    log(f"saved {out} ({len(P)} rows)")


if __name__ == "__main__":
    main()
