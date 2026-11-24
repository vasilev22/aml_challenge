"""
Evaluate the left/right test (flip_test.py output) on train.

A. raw ViT-L maps: flip-averaged (usual) vs plain vs mirrored source, per-pair orientation
   choice by each test-time score, and the per-pair oracle (upper bound of the idea).
B. does the orientation-chosen map help the current early-fusion pipeline?
   B1 as an extra member of the coarse vote (would need re-refinement to use)
   B2 as an extra prior added to the final refined map (no re-extraction needed)
   Each against a control that adds the PLAIN map instead, so any gain is from the orientation.

RESULT (negative): best orientation rule 0.5735 (< always-mirror 0.5784); adding the chosen map
to the coarse vote or final map: best +0.1 (p = 0.8), same as the plain-map control.
Full output: experiments/log_eval_lr.txt
"""

import os
import sys
import json
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402
from early_fusion import BASE, RADIO_HEAD, RADIO_RAW, REFINERS, refine_path, mcnemar, WINDOW, ALPHA  # noqa: E402

SM = "cache/simmaps"
C = "s0.25_t0.15_m0.25_rect"
TAG = f"dinov2_vitl14_hf_798_{C}"
FLIPAVG = f"{SM}/train_dinov2_vitl14_hf_798_fp16_{C}.pt"
COARSE_W = [0.25, 0.75, 0.5, 0.75, 0.5]
FINAL_W = [0.75, 0.25, 1.5]


def to_window(m, crop_regions, win_regions, gw):
    """Resample crop-grid maps [N, g, g] onto each query's refinement window grid [N, gw, gw]."""
    n = len(m)
    steps = (torch.arange(gw, device=m.device) + 0.5) / gw
    xs = win_regions[:, 0:1] + steps[None] * win_regions[:, 2:3]          # [N, gw]
    ys = win_regions[:, 1:2] + steps[None] * win_regions[:, 3:4]
    u = (xs - crop_regions[:, 0:1]) / crop_regions[:, 2:3] * 2 - 1
    v = (ys - crop_regions[:, 1:2]) / crop_regions[:, 3:4] * 2 - 1
    grid = torch.stack([u[:, None, :].expand(n, gw, gw), v[:, :, None].expand(n, gw, gw)], -1)
    return F.grid_sample(m[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]


def main():
    q = pd.read_csv("data/train.csv")
    ids, T, S = q.id.tolist(), target_array(q), q.scale.to_numpy()
    scores = json.load(open(f"{SM}/train_lr_scores_{TAG}.json"))
    (zf, zp, zm), _, reg = load_maps([FLIPAVG, f"{SM}/train_lr_plain_{TAG}.pt", f"{SM}/train_lr_mirror_{TAG}.pt"], ids)
    ok = lambda m: errors(predict(m, reg, WINDOW), T, S) < .1
    ok_f, ok_p, ok_m = ok(zf), ok(zp), ok(zm)
    pair = q.pair_id.to_numpy()

    print("A. raw ViT-L 798 on the usual crops")
    print(f"   flip-averaged (usual)   {ok_f.mean():.4f}")
    print(f"   plain                   {ok_p.mean():.4f}")
    print(f"   mirrored source         {ok_m.mean():.4f}")
    by_pair = pd.DataFrame({"pair": pair, "p": ok_p, "m": ok_m}).groupby("pair").sum()
    oracle_mirror = set(by_pair.index[by_pair.m > by_pair.p])
    use = np.array([p in oracle_mirror for p in pair])
    print(f"   per-pair oracle         {np.where(use, ok_m, ok_p).mean():.4f}   "
          f"(mirror better on {len(oracle_mirror)}/{len(by_pair)} pairs, worse on {(by_pair.m < by_pair.p).sum()})")
    print(f"   per-query oracle        {(ok_p | ok_m).mean():.4f}")

    decisions = {}
    for key in ["kp", "dense", "mnn"]:
        delta = {p: s["mirror"][key] - s["plain"][key] for p, s in scores.items()}
        d = np.array([delta[p] for p in pair])
        for thr in [0.0, np.quantile(list(delta.values()), 0.75), np.quantile(list(delta.values()), 0.9)]:
            mir = d > thr
            decisions[f"pair {key} > {thr:.3g}"] = mir
    peak = lambda m: m.flatten(1).max(1).values.cpu().numpy()
    decisions["query: higher peak"] = peak(zm) > peak(zp)
    print("\n   orientation decision            mirror%   PCK    agree w/ oracle")
    for name, mir in decisions.items():
        pck = np.where(mir, ok_m, ok_p).mean()
        print(f"   {name:30s}  {mir.mean():6.1%}  {pck:.4f}   {(mir == use).mean():.1%}")
    best = max(decisions, key=lambda k: np.where(decisions[k], ok_m, ok_p).mean())
    mir = torch.tensor(decisions[best], device=zp.device)
    chosen = torch.where(mir[:, None, None], zm, zp)
    print(f"   -> using '{best}'")

    # B1. coarse vote member
    files = [*BASE, RADIO_HEAD, RADIO_RAW]
    z, g, r = load_maps(files, ids)
    coarse = blend(z, g, COARSE_W, 0.0)
    size = coarse.shape[-1]
    rs = lambda m: F.interpolate(m[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    ok_c = errors(predict(coarse, r, WINDOW), T, S) < .1
    print(f"\nB1. coarse vote {ok_c.mean():.4f}; adding a ViT-L map with weight w (sum of others {sum(COARSE_W)}):")
    for w in [0.25, 0.5, 1.0]:
        line = []
        for name, extra in [("plain", zp), ("chosen", chosen)]:
            o = errors(predict((coarse * sum(COARSE_W) + w * rs(extra)) / (sum(COARSE_W) + w), r, WINDOW), T, S) < .1
            gain, loss, p = mcnemar(ok_c, o)
            line.append(f"{name} {o.mean():.4f} (+{gain}/-{loss}, p={p:.3f})")
        print(f"   w {w:<4}  " + "   ".join(line))

    # B2. prior on the final refined map
    zr, gr, rr = load_maps([refine_path(b, res) for b, res in REFINERS.items()], ids)
    final = blend(zr, gr, FINAL_W, ALPHA)
    ok_final = errors(predict(final, rr, WINDOW), T, S) < .1
    gw = final.shape[-1]
    print(f"\nB2. final early-fusion map {ok_final.mean():.4f}; adding beta * (ViT-L map resampled onto the window):")
    for beta in [0.1, 0.25, 0.5, 1.0]:
        line = []
        for name, extra in [("plain", zp), ("chosen", chosen)]:
            o = errors(predict(final + beta * to_window(extra, reg, rr, gw), rr, WINDOW), T, S) < .1
            gain, loss, p = mcnemar(ok_final, o)
            line.append(f"{name} {o.mean():.4f} (+{gain}/-{loss}, p={p:.3f})")
        print(f"   beta {beta:<4}  " + "   ".join(line))


if __name__ == "__main__":
    main()
