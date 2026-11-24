"""
Candidate re-ranking with joint (pair-level) matching, on top of early fusion.

The correct point is among the top-3 peaks of the early-fusion map for 77% of train queries but
is picked for only 64%. This script re-ranks candidates per query:

Candidates (per query)
  final map (early fusion, refined windows) top-5 peaks   (slot 0 = current prediction)
  coarse vote map top-3 peaks (catches answers outside the refinement window), de-duplicated

Features (per candidate; all available at test time, nothing uses labels)
  * score of every model at the candidate: final map, coarse vote, and the 6 coarse models
    (ViT-B, DINOv2 head, fused head, RADIO head, RADIO raw, DINOv3 head), each as a per-query
    z-score and as the gap to that map's best peak
  * agreement: how many models' best points lie on the candidate
  * joint matching (pair context): every test pair has several query points. From the OTHER
    queries of the same pair (their source points and current predictions) a robust affine
    (RANSAC over triples) predicts where this query should land -> distance of the candidate to
    it; plus how close the candidate is to another query's prediction, and how far apart the two
    source points are (two different source points landing on one spot = likely confusion).
    Uses only the pair's own inputs (source points) and our own predictions.

Model: gradient-boosted trees, P(candidate correct). Out-of-fold with image-disjoint folds.
Joint matching is iterated: round 1 recomputes pair context from round-0 choices.

Writes submissions/rerank_joint.csv

RESULT (negative; do not submit rerank_joint.csv): out-of-fold local PCK@0.10 re-rank 0.6321,
joint round 0/1 0.6325 vs early fusion 0.6401. The pair-affine distance is weakly/misleadingly
informative (AUC 0.40): mirror-blind features swap all keypoints of a pair consistently.
A conservative switch-only variant reached +0.4 (p >= 0.14), not significant.
"""

import os
import sys
import json
import itertools
from math import comb

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, target_array, errors  # noqa: E402
from train_head import make_folds  # noqa: E402
from early_fusion import refine_path, REFINERS  # noqa: E402

SM = "cache/simmaps"
C = "s0.25_t0.15_m0.25_rect"
FINAL_W, ALPHA = [0.75, 0.25, 1.5], 0.6
COARSE = {"vitB": f"{SM}/train_dinov2_vitb14_798_fp16_{C}.pt",
          "head": f"{SM}/train_head_conv_h384_o256_nested.pt",
          "fused": f"{SM}/train_head_conv_h384_o256_nested_fused.pt",
          "radio_head": f"{SM}/train_head_radio1024_nested.pt",
          "radio_raw": f"{SM}/train_cradio_v4_h_1024_fp16_{C}.pt",
          "v3_head": f"{SM}/train_head_v3L_nested.pt"}
VOTE_W = [0.25, 0.75, 0.5, 0.75, 0.5, 0.0]          # early-fusion coarse vote
K_FINAL, K_COARSE = 5, 3
NEAR = 0.05                                          # "same spot", fraction of target crop size
CONTEXT = ["geo_dist", "geo_residual", "n_others", "nearest_other", "nearest_other_src_dist", "n_near_others"]


def zscore(m):
    f = m.float().flatten(1)
    return ((f - f.mean(1, keepdim=True)) / f.std(1, keepdim=True).clamp_min(1e-6)).view_as(m)


def peaks(m, reg, k, nms=3, r=2, t=0.03):
    """Top-k peaks (greedy NMS), each refined by the same windowed soft-argmax as the pipeline."""
    m, reg = m.float().cpu(), reg.float().cpu()
    n, gh, gw = m.shape
    work = m.clone()
    qi = torch.arange(n)[:, None, None]
    off = torch.arange(-r, r + 1)
    yy, xx = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    pts = []
    for _ in range(k):
        idx = work.flatten(1).argmax(1)
        r0, c0 = idx // gw, idx % gw
        rows = (r0[:, None, None] + off[None, :, None]).expand(n, len(off), len(off))
        cols = (c0[:, None, None] + off[None, None, :]).expand(n, len(off), len(off))
        valid = (rows >= 0) & (rows < gh) & (cols >= 0) & (cols < gw)
        v = m[qi, rows.clamp(0, gh - 1), cols.clamp(0, gw - 1)].masked_fill(~valid, float("-inf"))
        w = torch.softmax((v / t).flatten(1), 1).view_as(v)
        rr, cc = (w * rows).sum((1, 2)), (w * cols).sum((1, 2))
        pts.append(torch.stack([reg[:, 0] + (cc + .5) / gw * reg[:, 2], reg[:, 1] + (rr + .5) / gh * reg[:, 3]], 1))
        work[((yy[None] - r0[:, None, None]) ** 2 + (xx[None] - c0[:, None, None]) ** 2) <= nms ** 2] = float("-inf")
    return torch.stack(pts, 1).numpy()


def sample(m, reg, pts):
    """Map value at image points [N,K,2] (bilinear); NaN outside the map's region."""
    m, reg = m.float().cpu(), reg.float().cpu()
    p = torch.tensor(pts, dtype=torch.float32)
    u = (p[..., 0] - reg[:, None, 0]) / reg[:, None, 2]
    v = (p[..., 1] - reg[:, None, 1]) / reg[:, None, 3]
    grid = torch.stack([u * 2 - 1, v * 2 - 1], -1)[:, :, None, :]
    out = F.grid_sample(m[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]
    out[(u < 0) | (u > 1) | (v < 0) | (v > 1)] = float("nan")
    return out.numpy()


def robust_affine(s, p, crop, thr=0.1):
    """RANSAC over all triples: affine source -> target from other queries' (source, prediction)."""
    n = len(s)
    X = np.c_[s, np.ones(n)]
    best = (-1, None, 9.0)
    for tri in itertools.combinations(range(n), 3):
        A, *_ = np.linalg.lstsq(X[list(tri)], p[list(tri)], rcond=None)
        r = np.linalg.norm(X @ A - p, axis=1) / crop
        inl = r < thr
        score = (inl.sum(), -(r[inl].mean() if inl.any() else 9.0))
        if score > (best[0], -best[2]):
            best = (inl.sum(), inl, r[inl].mean() if inl.any() else 9.0)
    if best[0] < 3:
        return None, None
    A, *_ = np.linalg.lstsq(X[best[1]], p[best[1]], rcond=None)
    return A, float(np.median(np.linalg.norm(X[best[1]] @ A - p[best[1]], axis=1)))


def context(q, cand, P_cur, crop):
    """Pair-level features for every candidate, given the current predictions of the other queries."""
    out = np.full(cand.shape[:2] + (len(CONTEXT),), np.nan)
    src = q[["source_x", "source_y"]].to_numpy(float)
    for _, grp in q.groupby("pair_id"):
        idx = grp.index.to_numpy()
        spread = max(float(np.ptp(src[idx], 0).max()), 1.0)
        for i in idx:
            others = idx[idx != i]
            out[i, :, 2] = len(others)
            if len(others) >= 3:
                A, res = robust_affine(src[others], P_cur[others], crop[i])
                if A is not None:
                    out[i, :, 0] = np.linalg.norm(cand[i] - np.append(src[i], 1) @ A, axis=1) / crop[i]
                    out[i, :, 1] = res / crop[i]
            if len(others):
                d = np.linalg.norm(cand[i][:, None] - P_cur[others][None], axis=-1) / crop[i]
                out[i, :, 3] = d.min(1)
                out[i, :, 4] = np.linalg.norm(src[i] - src[others[d.argmin(1)]], axis=1) / spread
                out[i, :, 5] = (d < NEAR).sum(1)
    return out


def build(split):
    """Candidates [N,K,2], validity [N,K], base features [N,K,F], crop sizes, the query table."""
    q = pd.read_csv(f"data/{split}.csv")
    ids = q.id.tolist()
    fz, fg, fr = load_maps([refine_path(b, res, split) for b, res in REFINERS.items()], ids)
    fin = blend(fz, fg, FINAL_W, ALPHA)
    cz, cg, cr = load_maps([p.replace("/train_", f"/{split}_") for p in COARSE.values()], ids)
    vote = blend(cz, cg, VOTE_W, 0.0)
    crop = torch.maximum(cr[:, 2], cr[:, 3]).cpu().numpy()

    cand = np.concatenate([peaks(fin, fr, K_FINAL), peaks(vote, cr, K_COARSE)], 1)
    K = cand.shape[1]
    valid = np.ones((len(q), K), bool)
    for k in range(K_FINAL, K):
        valid[:, k] = np.linalg.norm(cand[:, :k] - cand[:, k:k + 1], axis=-1).min(1) / crop > 0.03

    maps = [("final", fin, fr), ("vote", vote, cr)] + [(name, m, cr) for name, m in zip(COARSE, cz)]
    cols, feats = ["slot", "is_final_peak"], [np.broadcast_to(np.arange(K), (len(q), K)),
                                             np.broadcast_to(np.arange(K) < K_FINAL, (len(q), K))]
    best_points = []
    for name, m, reg in maps:
        zm = zscore(m)
        val = sample(zm, reg, cand)
        feats += [val, val - zm.flatten(1).max(1).values.cpu().numpy()[:, None]]
        cols += [f"{name}_z", f"{name}_gap"]
        best_points.append(peaks(m, reg, 1)[:, 0])
    agree = sum((np.linalg.norm(cand - b[:, None], axis=-1) / crop[:, None]) < NEAR for b in best_points)
    feats += [agree, np.linalg.norm(cand - cand[:, :1], axis=-1) / crop[:, None],
              np.linalg.norm(cand - cand[:, K_FINAL:K_FINAL + 1], axis=-1) / crop[:, None]]
    cols += ["agree", "dist_current", "dist_vote_top"]
    return q, cand, valid, np.stack(feats, -1).astype(float), cols, crop


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def choose(prob, valid, cand):
    p = np.where(valid, prob, -1.0)
    return cand[np.arange(len(cand)), p.argmax(1)], p.argmax(1)


def mcnemar(a, b):
    gain, loss = int((~a & b).sum()), int((a & ~b).sum())
    n = gain + loss
    p = 2 * sum(comb(n, k) for k in range(0, min(gain, loss) + 1)) / 2 ** n if n else 1.0
    return gain, loss, min(p, 1.0)


def main():
    q, cand, valid, base, cols, crop = build("train")
    T, S = target_array(q), q.scale.to_numpy()
    N, K = valid.shape
    d = np.linalg.norm(cand[:, :, None] - T[:, None], axis=-1) / S[:, None, None]
    y = (np.nan_to_num(d, nan=9).min(-1) < .1)
    ok0 = y[:, 0]
    print(f"current (early fusion)      {ok0.mean():.4f}")
    print(f"oracle over candidates      {(y & valid).any(1).mean():.4f}   ({valid.sum(1).mean():.1f} candidates per query)")

    folds = q.pair_id.map(make_folds(q, 5, 0)[0]).to_numpy()
    ctx0 = context(q, cand, cand[:, 0], crop)

    def run(use_context):
        X0 = np.concatenate([base, ctx0], -1) if use_context else base
        prob0, models = np.zeros((N, K)), {}
        for f in range(5):
            tr = (folds != f)[:, None] & valid
            models[f] = model().fit(X0[tr], y[tr])
            prob0[folds == f] = models[f].predict_proba(X0[folds == f].reshape(-1, X0.shape[-1]))[:, 1] \
                .reshape(-1, K)
        P0, pick0 = choose(prob0, valid, cand)
        ok_r0 = y[np.arange(N), pick0]
        if not use_context:
            return ok_r0, None, models
        X1 = np.concatenate([base, context(q, cand, P0, crop)], -1)          # joint matching, round 1
        prob1 = np.zeros((N, K))
        for f in range(5):
            prob1[folds == f] = models[f].predict_proba(X1[folds == f].reshape(-1, X1.shape[-1]))[:, 1] \
                .reshape(-1, K)
        ok_r1 = y[np.arange(N), choose(prob1, valid, cand)[1]]
        return ok_r0, ok_r1, models

    ok_nc, _, _ = run(False)
    ok_r0, ok_r1, _ = run(True)
    print("\nout-of-fold (image-disjoint folds):")
    for name, ok in [("re-rank, no pair context", ok_nc), ("re-rank + joint matching, round 0", ok_r0),
                     ("re-rank + joint matching, round 1", ok_r1)]:
        gain, loss, p = mcnemar(ok0, ok)
        print(f"  {name:36s} {ok.mean():.4f}  {ok.mean() - ok0.mean():+.4f}  (fixed {gain}, broke {loss}, p = {p:.4f})")
    use_round1 = ok_r1.mean() > ok_r0.mean()

    # test: fit on all of train, same procedure
    X0 = np.concatenate([base, ctx0], -1)
    final_model = model().fit(X0[valid], y[valid])
    tq, tcand, tvalid, tbase, _, tcrop = build("test")
    tK = tcand.shape[1]
    prob = final_model.predict_proba(np.concatenate([tbase, context(tq, tcand, tcand[:, 0], tcrop)], -1)
                                     .reshape(-1, X0.shape[-1]))[:, 1].reshape(-1, tK)
    P, pick = choose(prob, tvalid, tcand)
    if use_round1:
        prob = final_model.predict_proba(np.concatenate([tbase, context(tq, tcand, P, tcrop)], -1)
                                         .reshape(-1, X0.shape[-1]))[:, 1].reshape(-1, tK)
        P, pick = choose(prob, tvalid, tcand)
    print(f"\nchanged the prediction for {np.mean(pick != 0):.1%} of test queries "
          f"(train, out-of-fold: {np.mean(ok_r1 != ok0) if use_round1 else np.mean(ok_r0 != ok0):.1%} changed correctness)")
    out = "submissions/rerank_joint.csv"
    pd.DataFrame({"id": tq.id, "prediction": [json.dumps([round(float(a), 2), round(float(b), 2)]) for a, b in P]}) \
        .to_csv(out, index=False)
    print(f"saved {out} (round {1 if use_round1 else 0})")


if __name__ == "__main__":
    main()
