"""
Voto tra varianti (nessuna GPU): per ogni query sceglie il punto previsto su cui concordano piu' varianti.

    python experiments/vote_variants.py --cache /kaggle/input/datasets/axelromanelli/cache-advml/cache --work cache

--cache : dataset (mappe ViT-B 798 e testa)
--work  : cartella con mappe ViT-B 1008 e mappe di refine (default "cache")
Le varianti i cui file mancano vengono saltate (e dichiarate).
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd

C = "s0.25_t0.15_m0.25_rect"


def vote(P, scale, tau, prior, mean=False):
    """P: [K,N,2] punti previsti (pixel target); scale: [N]; prior: [K] spareggio (piu' alto = piu' fidato).
    Sceglie il punto con piu' sostenitori entro tau*scale; con mean=True media i sostenitori."""
    K, N, _ = P.shape
    D = np.linalg.norm(P[:, None] - P[None], axis=-1) / scale[None, None]     # [K,K,N]
    support = (D < tau).sum(1).astype(float) + 1e-3 * np.asarray(prior, float)[:, None]
    j = support.argmax(0)
    out = P[j, np.arange(N)]
    if mean:
        near = D[j, :, np.arange(N)] < tau                                    # [N,K]
        out = (P.transpose(1, 0, 2) * near[..., None]).sum(1) / near.sum(1, keepdims=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--work", default="cache")
    ap.add_argument("--refine_dir", default=None, help="default: --work")
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()
    refine_dir = args.refine_dir or args.work

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from evaluate_maps import load_maps, blend, predict, target_array, errors

    q = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    ids = q["id"].tolist()
    targets, scale = target_array(q), q["scale"].to_numpy()

    def run(paths, weights, alpha, method):
        z, g, r = load_maps(paths, ids)
        return predict(blend(z, g, weights, alpha), r, method)

    W5, W3 = ("window", 2, 0.05), ("window", 2, 0.03)
    vitb798 = f"{args.cache}/simmaps/train_dinov2_vitb14_798_fp16_{C}.pt"
    vitb1008 = f"{args.work}/simmaps/train_dinov2_vitb14_1008_fp16_{C}.pt"
    head = f"{args.cache}/simmaps/train_head_conv_h384_o256_nested.pt"
    refine = [f"{refine_dir}/simmaps/train_refine_{b}_448_f0.4_coarse_BHF.pt"
              for b in ("dinov2_vitb14", "dinov2_vitl14_hf")]

    recipes = {   # nome: (file richiesti, funzione), in ordine di priorita' crescente per lo spareggio
        "vitb798": ([vitb798], lambda: run([vitb798], [1.0], 0.0, W5)),
        "vitb1008": ([vitb1008], lambda: run([vitb1008], [1.0], 0.0, W5)),
        "head": ([head], lambda: run([head], [1.0], 0.0, W5)),
        "coarse": ([vitb798, head], lambda: run([vitb798, head], [0.25, 0.75], 0.0, W3)),
        "final": (refine, lambda: run(refine, [0.75, 0.25], 0.6, W3)),
    }
    preds = {}
    for name, (files, fn) in recipes.items():
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            print(f"[salto] {name}: manca {missing[0]}")
            continue
        preds[name] = fn()
    names = list(preds)
    E = {k: errors(p, targets, scale) < 0.10 for k, p in preds.items()}

    print("\n=== PCK@0.10 per variante ===")
    for k in names:
        print(f"{k:10s} {E[k].mean():.4f}")
    print(f"oracolo (almeno una giusta): {np.any([E[k] for k in names], axis=0).mean():.4f}")

    base = {k: E[k] for k in ("coarse", "final") if k in E}
    rows = []
    for label, subset in [("tutte", names), ("senza 1008", [n for n in names if n != "vitb1008"])]:
        if len(subset) < 3:
            continue
        P = np.stack([preds[n] for n in subset])
        prior = list(range(len(subset)))
        for tau in (0.03, 0.05, 0.08, 0.10, 0.15):
            for mean in (False, True):
                ok = errors(vote(P, scale, tau, prior, mean), targets, scale) < 0.10
                row = {"insieme": label, "tau": tau, "media": mean, "PCK": round(ok.mean(), 4)}
                for b, eb in base.items():
                    row[f"+{b}"] = int((ok & ~eb).sum())
                    row[f"-{b}"] = int((~ok & eb).sum())
                rows.append(row)
    print("\n=== Voto (+X = query guadagnate rispetto a X, -X = perse) ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()