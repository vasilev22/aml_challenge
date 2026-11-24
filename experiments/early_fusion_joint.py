"""
Early fusion + joint ViT-L/RADIO head: same as early_fusion.py, but the coarse vote also contains
the joint head (weight 1.0, best on out-of-fold train maps, eval_joint.py). Refinement windows and
the final blend are kept exactly as in early_fusion.py (B 0.75, L 0.25, RADIO 1.5, alpha 0.6), so
the comparison with early_fusion_DR (local 0.6401) is like for like.
Writes submissions/early_fusion_joint.csv

RESULT: local PCK@0.10 0.6477 vs 0.6401 (fixed 71, broke 52, McNemar p = 0.104); best local so far.
Changes 14.4% of test predictions vs early_fusion_DR.csv. Not yet submitted to Kaggle.
"""

import os
import sys
import json
import subprocess

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402
from early_fusion import BASE, RADIO_HEAD, RADIO_RAW, REFINERS, WINDOW, ALPHA, SM, mcnemar  # noqa: E402
from early_fusion import refine_path as refine_path_current  # noqa: E402

JOINT = f"{SM}/train_head_joint_vitlR_nested.pt"
MEMBERS = list(zip([*BASE, RADIO_HEAD, RADIO_RAW, JOINT], [0.25, 0.75, 0.5, 0.75, 0.5, 1.0]))
NAME = "coarse_BHFRJ"
FINAL_W = [0.75, 0.25, 1.5]


def refine_path(backbone, res, split="train"):
    return f"{SM}/{split}_refine_{backbone}_{res}_f0.4_{NAME}.pt"


def main():
    for split in ["train", "test"]:
        for backbone, res in REFINERS.items():
            if os.path.exists(refine_path(backbone, res, split)):
                continue
            print(f"refining with {backbone} ({split}) ...", flush=True)
            subprocess.run([sys.executable, "experiments/refine_points.py", "--split", split, "--backbone", backbone,
                            "--maps", *[f for f, _ in MEMBERS], "--weights", *[str(w) for _, w in MEMBERS],
                            "--alpha", "0.0", "--window", "2", "0.03", "--frac", "0.4", "--res", str(res),
                            "--name", NAME], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    q = pd.read_csv("data/train.csv")
    ids, T, S = q.id.tolist(), target_array(q), q.scale.to_numpy()

    def final_ok(paths, w, alpha):
        z, g, r = load_maps(paths, ids)
        return errors(predict(blend(z, g, w, alpha), r, WINDOW), T, S) < .1

    ok_cur = final_ok([refine_path_current(b, r) for b, r in REFINERS.items()], FINAL_W, ALPHA)
    new = [refine_path(b, r) for b, r in REFINERS.items()]
    ok_new = final_ok(new, FINAL_W, ALPHA)
    gain, loss, p = mcnemar(ok_cur, ok_new)
    print(f"early fusion (current)     {ok_cur.mean():.4f}")
    print(f"+ joint head in coarse     {ok_new.mean():.4f}   (fixed {gain}, broke {loss}, p = {p:.3f})")
    print("   (for information, other final settings:", ", ".join(
        f"RADIO {wr} alpha {a}: {final_ok(new, [0.75, 0.25, wr], a).mean():.4f}"
        for wr, a in [(1.0, 0.6), (1.5, 0.8), (2.0, 0.6)]) + ")")

    t = pd.read_csv("data/test.csv")
    tz, tg, tr = load_maps([p.replace("/train_", "/test_") for p in new], t.id.tolist())
    P = predict(blend(tz, tg, FINAL_W, ALPHA), tr, WINDOW)
    out = "submissions/early_fusion_joint.csv"
    pd.DataFrame({"id": t.id, "prediction": [json.dumps([round(float(x), 2), round(float(y), 2)]) for x, y in P]}) \
        .to_csv(out, index=False)
    old = pd.read_csv("submissions/early_fusion_DR.csv").set_index("id").prediction
    moved = np.array([np.linalg.norm(np.subtract(json.loads(old[i]), p)) > 1 for i, p in zip(t.id, P)])
    print(f"saved {out}; {moved.mean():.1%} of test predictions differ from early_fusion_DR.csv")


if __name__ == "__main__":
    main()
