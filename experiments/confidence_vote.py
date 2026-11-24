"""
Confidence voting between two complete pipelines (final refined maps), per query.

Pipelines
  D : DINOv2 best (coarse ViT-B + head + fused head -> refine ViT-B/L, recipe)   [Kaggle 0.594]
  R : C-RADIOv4-H only (RADIO head + raw RADIO -> refine RADIO 512, alpha 0.6)

Per query, test-time-available features: peak height and peak margin of each pipeline's final
map, and the distance between the two predictions (relative to the target crop size).

Selectors compared (all scored out-of-fold with image-disjoint folds, so numbers are honest):
  margin rule  : take the pipeline whose z-scored peak margin is larger (no fitting)
  logistic     : logistic regression "is R right where D is wrong?" on the features above
  + agree avg  : if the two points are within tau of each other, use their midpoint

Writes submissions/confvote_D_R.csv with the best selector (fit on all of train).

RESULT: D 0.6108, R 0.6152, oracle 0.717; best selector (out-of-fold) 0.6236. Superseded by
early fusion (0.6401). Not submitted.
"""

import os
import sys
import json
from math import comb

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402
from eval_voter import confidence  # noqa: E402
from train_head import make_folds  # noqa: E402

SM = "cache/simmaps"
C = "s0.25_t0.15_m0.25_rect"
PIPELINES = {
    "D": dict(maps=[f"{SM}/train_refine_dinov2_vitb14_448_f0.4_coarse_BHF.pt",
                    f"{SM}/train_refine_dinov2_vitl14_hf_448_f0.4_coarse_BHF.pt"], weights=[0.75, 0.25]),
    "R": dict(maps=[f"{SM}/train_refine_cradio_v4_h_512_f0.4_coarse_R.pt"], weights=[1.0]),
}
ALPHA, METHOD = 0.6, ("window", 2, 0.03)
CROP_MAPS = f"{SM}/train_dinov2_vitb14_798_fp16_{C}.pt"     # its regions = target crop boxes
TAUS = [0.0, 0.02, 0.04, 0.06, 0.08]


def mcnemar(a, b):
    gain, loss = int((~a & b).sum()), int((a & ~b).sum())
    n = gain + loss
    p = 2 * sum(comb(n, k) for k in range(0, min(gain, loss) + 1)) / 2 ** n if n else 1.0
    return gain, loss, min(p, 1.0)


def run_pipeline(spec, split, ids):
    paths = [p.replace("/train_", f"/{split}_") for p in spec["maps"]]
    z, g, r = load_maps(paths, ids)
    m = blend(z, g, spec["weights"], ALPHA)
    height, margin = confidence(m)
    return predict(m, r, METHOD), height, margin


def features(split, ids):
    out = {k: run_pipeline(v, split, ids) for k, v in PIPELINES.items()}
    crop = load_maps([CROP_MAPS.replace("/train_", f"/{split}_")], ids)[2].cpu()
    size = np.maximum(crop[:, 2].numpy(), crop[:, 3].numpy())
    dist = np.linalg.norm(out["D"][0] - out["R"][0], axis=1) / size
    zs = lambda v: (v - v.mean()) / v.std()
    X = np.stack([zs(out["D"][1]), zs(out["D"][2]), zs(out["R"][1]), zs(out["R"][2]), dist,
                  zs(out["R"][2]) - zs(out["D"][2])], 1)
    return out, X, dist


def fit_logistic(X, y, l2=1e-2, steps=300):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return lambda Z: torch.sigmoid(torch.tensor((Z - mu) / sd, dtype=torch.float32) @ w + b).detach().numpy()


def combine(P_D, P_R, choose_R, dist, tau):
    P = np.where(choose_R[:, None], P_R, P_D)
    agree = dist < tau
    P[agree] = (P_D[agree] + P_R[agree]) / 2
    return P


def main():
    q = pd.read_csv("data/train.csv")
    ids, T, S = q.id.tolist(), target_array(q), q.scale.to_numpy()
    out, X, dist = features("train", ids)
    P_D, P_R = out["D"][0], out["R"][0]
    ok_D, ok_R = errors(P_D, T, S) < .1, errors(P_R, T, S) < .1
    print(f"D (DINOv2 best)   {ok_D.mean():.4f}")
    print(f"R (RADIO only)    {ok_R.mean():.4f}")
    print(f"oracle            {(ok_D | ok_R).mean():.4f}   (R fixes {(ok_R & ~ok_D).mean():.1%}, "
          f"D fixes {(ok_D & ~ok_R).mean():.1%}, both right {(ok_D & ok_R).mean():.1%})")
    print(f"pipelines agree (< 0.05 of crop) on {(dist < .05).mean():.1%} of queries; "
          f"accuracy when they agree {ok_D[dist < .05].mean():.3f}, when they disagree D {ok_D[dist >= .05].mean():.3f} / R {ok_R[dist >= .05].mean():.3f}\n")

    fold_of_pair, _ = make_folds(q, 5, 0)
    folds = q.pair_id.map(fold_of_pair).to_numpy()
    results = {}

    # 1. margin rule (no fitting)
    rule = X[:, 5] > 0
    for tau in TAUS:
        ok = errors(combine(P_D, P_R, rule, dist, tau), T, S) < .1
        results[f"margin rule, tau {tau}"] = ok

    # 2. logistic selector, out-of-fold
    p_R = np.zeros(len(q))
    for f in range(5):
        train = (folds != f) & (ok_D != ok_R)                       # learn only where exactly one is right
        model = fit_logistic(X[train], ok_R[train].astype(float))
        p_R[folds == f] = model(X[folds == f])
    for thr in [0.4, 0.5, 0.6]:
        for tau in TAUS:
            ok = errors(combine(P_D, P_R, p_R > thr, dist, tau), T, S) < .1
            results[f"logistic thr {thr}, tau {tau}"] = ok

    print(f"{'selector (out-of-fold)':32s} PCK     vs D")
    for name, ok in sorted(results.items(), key=lambda kv: -kv[1].mean())[:8]:
        gain, loss, p = mcnemar(ok_D, ok)
        print(f"{name:32s} {ok.mean():.4f}  {ok.mean() - ok_D.mean():+.4f}  (fixed {gain}, broke {loss}, p = {p:.3f})")

    best = max(results, key=lambda k: results[k].mean())
    print(f"\nBEST: {best}")
    # test submission with the best selector, fit on all of train
    t = pd.read_csv("data/test.csv")
    tout, tX, tdist = features("test", t.id.tolist())
    if best.startswith("logistic"):
        thr, tau = float(best.split()[2].rstrip(",")), float(best.split()[-1])
        model = fit_logistic(X[ok_D != ok_R], ok_R[ok_D != ok_R].astype(float))
        choose = model(tX) > thr
    else:
        tau = float(best.split()[-1])
        choose = tX[:, 5] > 0
    P = combine(tout["D"][0], tout["R"][0], choose, tdist, tau)
    print(f"test: chose RADIO for {choose.mean():.1%} of queries")
    out_path = "submissions/confvote_D_R.csv"
    pd.DataFrame({"id": t.id, "prediction": [json.dumps([round(float(x), 2), round(float(y), 2)]) for x, y in P]}) \
        .to_csv(out_path, index=False)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
