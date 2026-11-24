"""
Pre-merge two crop-feature files (same crops) into one disk-backed array, for
train_head.py --features <out>.npy (read lazily through a memory map, so the merged set never
has to fit in RAM). Each part L2-normalised separately, extra resampled to the main grid
(train_head.merge_features).

  python experiments/merge_features.py --main cache/features/train_dinov2_vitl14_hf_798_fp16_C.pt \
      --extra cache/features/train_cradio_v4_h_1024_fp16_C.pt --out cache/features/train_vitlR_C.npy
Writes <out>.npy  [pairs, 2 (source/target), C_main + C_extra, g, g] fp16  and  <out>.json (keys, regions).
"""

import os
import sys
import json
import argparse
import warnings

import numpy as np
import torch
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_head import merge_features  # noqa: E402

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", required=True)
    parser.add_argument("--extra", required=True)
    parser.add_argument("--out", required=True, help="path ending in .npy")
    args = parser.parse_args()
    main_f = torch.load(args.main, mmap=True)
    extra_f = torch.load(args.extra, mmap=True)
    keys = list(main_f)
    first = merge_features({keys[0]: main_f[keys[0]]}, {keys[0]: extra_f[keys[0]]})[keys[0]]
    arr = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float16, shape=(len(keys), 2, *first["fs"].shape))
    meta = {}
    for i, key in enumerate(tqdm(keys, desc="merge")):
        m = merge_features({key: main_f[key]}, {key: extra_f[key]})[key]
        arr[i, 0], arr[i, 1] = m["fs"].numpy(), m["ft"].numpy()
        meta[key] = {"rs": list(m["rs"]), "rt": list(m["rt"])}
        if i % 50 == 0:
            arr.flush()
    arr.flush()
    json.dump(meta, open(args.out[:-4] + ".json", "w"))
    print("Saved", args.out, arr.shape)


if __name__ == "__main__":
    main()
