"""
Left/right test (after "Telling Left from Right", Zhang et al. CVPR 2024: test-time pose alignment).

Our usual features are flip-TTA averaged, which blurs left vs right on purpose. Here, per pair,
on the usual zoom crops and WITHOUT flip averaging, we extract
    f_s  : source crop                f_m : mirrored source crop       f_t : target crop
and build, for every query, two similarity maps on the target-crop grid:
    plain    : f_s at the source point            vs f_t
    mirrored : f_m at the mirrored source point   vs f_t   (x -> crop_w - x)
If the target object faces the other way, the mirrored source has the target's pose, so
"left paw" features line up with the target's left paw instead of its right paw.

Per-pair orientation scores (test-time available, no labels) are saved for both orientations:
    kp    : mean over the pair's source points of the best similarity in the target crop
    dense : mean over all source-crop patches of the best similarity in the target crop
    mnn   : number of mutual nearest neighbours between source and target crop patches

Writes cache/simmaps/{split}_lr_{plain,mirror}_{backbone}_{res}_{crops}.pt and
       cache/simmaps/{split}_lr_scores_{backbone}_{res}_{crops}.json

RESULT (negative, see eval_lr.py): raw ViT-L flip-averaged 0.5764, plain 0.5463, mirrored 0.5784,
per-pair orientation oracle 0.6112 - but no test-time score detects the orientation
(AUC 0.45-0.52 on the 185 pairs where it matters), so the idea gives no gain.
"""

import os
import sys
import json
import time
import argparse

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zoom_pipeline import Backbone, load_image, preprocess, DEVICE  # noqa: E402
from dino_v2_param_testing import sample_source  # noqa: E402

C = "s0.25_t0.15_m0.25_rect"


def orientation_scores(fs, ft, vq):
    """fs, ft: [C, h, w] unit features; vq: [Q, C] unit source-point vectors."""
    s, t = fs.flatten(1).T, ft.flatten(1)
    sim = s @ t                                            # [Ns, Nt]
    best_t, nn_t = sim.max(1)
    nn_s = sim.argmax(0)
    mutual = (nn_s[nn_t] == torch.arange(len(s), device=s.device)).sum()
    return {"kp": float((vq @ t).max(1).values.mean()), "dense": float(best_t.mean()), "mnn": int(mutual)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--backbone", default="dinov2_vitl14_hf")
    parser.add_argument("--res", type=int, default=798)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--cache_dir", default="cache")
    args = parser.parse_args()
    start = time.time()

    queries = pd.read_csv(os.path.join(args.data_dir, f"{args.split}.csv"))
    pairs = {p["pair_id"]: p for p in json.load(open(os.path.join(args.data_dir, f"{args.split}_pairs.json")))["pairs"]}
    boxes = json.load(open(os.path.join(args.cache_dir, "boxes", f"{args.split}_{C}.json")))
    backbone = Backbone(args.backbone, fp16=True)
    g = args.res // backbone.patch
    n = len(queries)
    maps = {k: torch.zeros(n, g, g, dtype=torch.float16) for k in ("plain", "mirror")}
    regions = torch.zeros(n, 4, dtype=torch.float32)
    scores = {}

    for pair_id, group in tqdm(queries.groupby("pair_id", sort=False), desc=f"left/right {args.backbone}"):
        meta, box = pairs[pair_id], boxes[pair_id]
        src = load_image(os.path.join(args.data_dir, meta["source_image"]))
        tgt = load_image(os.path.join(args.data_dir, meta["target_image"]))
        xs, rs = preprocess(src, box["source_box"], args.res, backbone.mean, backbone.std)
        xt, rt = preprocess(tgt, box["target_box"], args.res, backbone.mean, backbone.std)
        with torch.inference_mode():
            f = F.normalize(backbone(torch.stack([xs, xs.flip(-1), xt]).to(DEVICE)), dim=1)
        fs, fm, ft = f[0], f[1], f[2]

        points = torch.tensor(group[["source_x", "source_y"]].to_numpy(), dtype=torch.float32, device=DEVICE)
        local = points - torch.tensor([rs[0], rs[1]], dtype=torch.float32, device=DEVICE)
        mirrored = torch.stack([rs[2] - local[:, 0], local[:, 1]], 1)
        vs = sample_source(fs, local, (rs[2], rs[3]), "bilinear")
        vm = sample_source(fm, mirrored, (rs[2], rs[3]), "bilinear")
        q = len(points)
        rows = torch.as_tensor(group.index.to_numpy())
        maps["plain"][rows] = (vs @ ft.flatten(1)).view(q, g, g).half().cpu()
        maps["mirror"][rows] = (vm @ ft.flatten(1)).view(q, g, g).half().cpu()
        regions[rows] = torch.tensor(rt, dtype=torch.float32)
        scores[pair_id] = {"plain": orientation_scores(fs, ft, vs), "mirror": orientation_scores(fm, ft, vm)}

    tag = f"{args.backbone}_{args.res}_{C}"
    for k, m in maps.items():
        path = os.path.join(args.cache_dir, "simmaps", f"{args.split}_lr_{k}_{tag}.pt")
        torch.save({"ids": queries["id"].tolist(), "zoom": m, "glob": m.clone(), "regions": regions,
                    "backbone": args.backbone, "res": args.res, "crops": C, "split": args.split}, path)
        print("Saved", path)
    path = os.path.join(args.cache_dir, "simmaps", f"{args.split}_lr_scores_{tag}.json")
    json.dump(scores, open(path, "w"))
    print(f"Saved {path}  ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
