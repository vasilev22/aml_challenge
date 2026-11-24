"""
Is a new model useful as a voter? Scores a candidate map file (train, cached) against the current
coarse stage on three questions:

  1. Alone: PCK of the candidate vs raw DINOv2 ViT-L on the same crops.
  2. Complementarity: queries it gets right that the current coarse vote gets wrong (and back),
     i.e. the ceiling for any voting / selection scheme.
  3. Confidence: does its peak sharpness tell when it's right? (ROC AUC of "correct")
  4. Soft vote: best weight for the candidate in the current coarse vote, with a McNemar test.

Usage
  python experiments/eval_voter.py --candidate cache/simmaps/train_cradio_v4_h_800_fp16_s0.25_t0.15_m0.25_rect.pt
"""

import os
import sys
import argparse
from math import comb

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402

C = "s0.25_t0.15_m0.25_rect"
SM = "cache/simmaps"
VITL = f"{SM}/train_dinov2_vitl14_hf_798_fp16_{C}.pt"
BASE = {f"{SM}/train_dinov2_vitb14_798_fp16_{C}.pt": 0.25,          # current best coarse vote
        f"{SM}/train_head_conv_h384_o256_nested.pt": 0.75,
        f"{SM}/train_head_conv_h384_o256_nested_fused.pt": 0.5}
WINDOW = ("window", 2, 0.03)
STEPS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def mcnemar(a, b):
    gain, loss = int((~a & b).sum()), int((a & ~b).sum())
    n = gain + loss
    p = 2 * sum(comb(n, k) for k in range(0, min(gain, loss) + 1)) / 2 ** n if n else 1.0
    return gain, loss, min(p, 1.0)


def auc(score, label):
    """ROC AUC via ranks (probability a correct query scores higher than a wrong one)."""
    r = pd.Series(score).rank().to_numpy()
    pos = label.sum()
    return (r[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos))


def confidence(m, radius=3):
    """Peak height and margin over the best peak > radius cells away, per query."""
    m = m.float().cpu()
    flat = m.flatten(1)
    top, idx = flat.max(1)
    g = m.shape[-1]
    yy, xx = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
    py, px = (idx // g)[:, None, None], (idx % g)[:, None, None]
    far = ((yy[None] - py) ** 2 + (xx[None] - px) ** 2) > radius ** 2
    second = torch.where(far, m.float(), torch.tensor(-1e9)).flatten(1).max(1).values
    return top.numpy(), (top - second).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()

    q = pd.read_csv("data/train.csv")
    ids, T, S = q.id.tolist(), target_array(q), q.scale.to_numpy()
    files = [VITL, *BASE, args.candidate]
    z, g, r = load_maps(files, ids)
    ok = lambda m: errors(predict(m, r, WINDOW), T, S) < .1

    vitl_ok, cand_ok = ok(z[0]), ok(z[-1])
    base_w = list(BASE.values())
    base_ok = ok(blend(z[1:4], g[1:4], base_w, 0.0))
    name = os.path.basename(args.candidate)
    print(f"candidate: {name}\n")
    print("1. ALONE (raw, same crops)")
    print(f"   DINOv2 ViT-L raw  {vitl_ok.mean():.4f}")
    print(f"   candidate         {cand_ok.mean():.4f}   ({cand_ok.mean() - vitl_ok.mean():+.4f})")
    print(f"   current coarse vote (ViT-B + head + fused head)  {base_ok.mean():.4f}\n")

    print("2. COMPLEMENTARITY vs current coarse vote")
    print(f"   candidate right, vote wrong  {(cand_ok & ~base_ok).mean():.1%}  <- what voting could fix")
    print(f"   vote right, candidate wrong  {(~cand_ok & base_ok).mean():.1%}")
    print(f"   both wrong                   {(~cand_ok & ~base_ok).mean():.1%}")
    print(f"   oracle (either right)        {(cand_ok | base_ok).mean():.4f}   vs vote {base_ok.mean():.4f}")
    print(f"   same check vs raw ViT-L: candidate fixes {(cand_ok & ~vitl_ok).mean():.1%}, "
          f"oracle {(cand_ok | vitl_ok).mean():.4f}\n")

    top, margin = confidence(z[-1])
    print("3. CONFIDENCE (does a sharp peak mean 'correct'? AUC 0.5 = no signal, 1.0 = perfect)")
    print(f"   peak height AUC {auc(top, cand_ok):.3f} | peak margin AUC {auc(margin, cand_ok):.3f}")
    vtop, vmargin = confidence(z[0])
    print(f"   (raw ViT-L for comparison: height {auc(vtop, vitl_ok):.3f}, margin {auc(vmargin, vitl_ok):.3f})\n")

    print("4. SOFT VOTE: add candidate to the current coarse vote")
    best = (base_ok.mean(), 0.0, base_ok)
    for w in STEPS:
        o = ok(blend(z[1:], g[1:], base_w + [w], 0.0))
        print(f"   weight {w:<4} -> {o.mean():.4f}")
        if o.mean() > best[0]:
            best = (o.mean(), w, o)
    gain, loss, p = mcnemar(base_ok, best[2])
    print(f"   BEST weight {best[1]}: {base_ok.mean():.4f} -> {best[0]:.4f}  "
          f"(fixed {gain}, broke {loss}, McNemar p = {p:.3f})")


if __name__ == "__main__":
    main()
