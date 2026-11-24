"""
Does the joint ViT-L + RADIO head improve the early-fusion coarse vote?
Coarse members: ViT-B raw, DINOv2 head, fused (ViT-L+SD) head, RADIO head, RADIO raw (current
weights 0.25 0.75 0.5 0.75 0.5) + the joint head with weight wj; optionally dropping the separate
DINOv2 / RADIO heads it could replace. Out-of-fold train maps, McNemar vs the current coarse vote.

RESULT: joint head alone 0.6116 (OOF; DINOv2 head 0.6068, RADIO head 0.5920); coarse vote
0.6429 -> 0.6481 with joint weight 1.0 (p = 0.27). End-to-end: early_fusion_joint.py.
"""

import os
import sys
import itertools

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402
from early_fusion import BASE, RADIO_HEAD, RADIO_RAW, WINDOW, mcnemar  # noqa: E402

JOINT = "cache/simmaps/train_head_joint_vitlR_nested.pt"
CURRENT = [0.25, 0.75, 0.5, 0.75, 0.5]


def main():
    q = pd.read_csv("data/train.csv")
    ids, T, S = q.id.tolist(), target_array(q), q.scale.to_numpy()
    z, g, r = load_maps([*BASE, RADIO_HEAD, RADIO_RAW, JOINT], ids)
    ok = lambda w: errors(predict(blend(z, g, w, 0.0), r, WINDOW), T, S) < .1
    ok_cur = ok(CURRENT + [0])
    ok_j = ok([0] * 5 + [1])
    print(f"current coarse vote {ok_cur.mean():.4f};  joint head alone {ok_j.mean():.4f}")
    print(f"   joint right & vote wrong {(ok_j & ~ok_cur).mean():.1%}, vote right & joint wrong {(~ok_j & ok_cur).mean():.1%}")
    rows = []
    for wj, keep_dino, keep_radio in itertools.product([0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [1, 0.5, 0], [1, 0.5, 0]):
        w = [0.25, 0.75 * keep_dino, 0.5, 0.75 * keep_radio, 0.5, wj]
        o = ok(w)
        rows.append((o.mean(), wj, keep_dino, keep_radio, o))
    rows.sort(key=lambda x: -x[0])
    print("\n  PCK     joint w  DINOv2-head x  RADIO-head x   vs current")
    for pck, wj, kd, kr, o in rows[:8]:
        gain, loss, p = mcnemar(ok_cur, o)
        print(f"  {pck:.4f}  {wj:<7}  {kd:<13}  {kr:<12} +{gain}/-{loss}  p={p:.3f}")
    simple = next(x for x in rows if x[1] == 0.75 and x[2] == 1 and x[3] == 1)
    gain, loss, p = mcnemar(ok_cur, simple[4])
    print(f"\n  untuned (joint 0.75, keep both heads): {simple[0]:.4f}  +{gain}/-{loss}  p={p:.3f}")


if __name__ == "__main__":
    main()
