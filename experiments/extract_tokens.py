"""
Estrae i token di DINOv2 ViT-L (HF) a META' RETE per i crop della pipeline, per il fine-tuning degli
ultimi blocchi (finetune_tail.py).

Per ogni coppia salva i token all'uscita del blocco --layer (prima degli ultimi 24-layer blocchi) di
  sorgente e target, in versione normale e riflessa (flip), piu' le regioni dei crop in pixel.
I crop sono quelli della pipeline: box di cache/boxes/{split}_{crops}.json (OBBLIGATORI: se mancano lo
script si ferma, non li ricalcola). Con --jitter / --color genera invece una COPIA AUMENTATA (box spostati
e ridimensionati, colore variato) da usare solo in training.

Uso (dalla radice del repo, con cache/boxes collegata ai box del dataset)
  python experiments/extract_tokens.py --split train
  python experiments/extract_tokens.py --split test
  python experiments/extract_tokens.py --split train --jitter 0.15 --color 0.25 --aug_seed 1   # copia aumentata

Spazio: ~6.6 MB per crop, ~26 MB per coppia (4 crop): train ~10 GB, test ~2.6 GB.
Si puo' riprendere: le coppie gia' salvate vengono saltate.
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm.auto import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
HF_NAME = "facebook/dinov2-large"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_image(path):
    with Image.open(path) as image:
        return TF.to_tensor(image.convert("RGB"))


def crop_resize(image, box, res, color=None):
    """Come zoom_pipeline.preprocess (crop -> resize res x res -> normalizza), con colore opzionale.
    Ritorna (tensore, regione x0,y0,w,h in pixel)."""
    _, height, width = image.shape
    if box is None:
        x0, y0, x1, y1 = 0, 0, width, height
    else:
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, min(x0, width - 1)), max(0, min(y0, height - 1))
        x1, y1 = max(x0 + 1, min(x1, width)), max(y0 + 1, min(y1, height))
    crop = image[:, y0:y1, x0:x1]
    if color is not None:
        b, c, s = color
        crop = TF.adjust_saturation(TF.adjust_contrast(TF.adjust_brightness(crop, b), c), s)
    x = TF.resize(crop, [res, res], antialias=True)
    return TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD), (x0, y0, x1 - x0, y1 - y0)


def jitter_box(box, size, rng, j, keep=None):
    """Sposta (fino a j*meta' lato) e ridimensiona (fattore 1+-j) un box; se `keep`=(lo,hi) lo allarga
    per contenere sempre quei punti. Poi taglia ai bordi dell'immagine."""
    width, height = size
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    s = rng.uniform(1 - j, 1 + j)
    cx = (x0 + x1) / 2 + rng.uniform(-j, j) * w / 2
    cy = (y0 + y1) / 2 + rng.uniform(-j, j) * h / 2
    nx0, nx1 = cx - w * s / 2, cx + w * s / 2
    ny0, ny1 = cy - h * s / 2, cy + h * s / 2
    if keep is not None:
        lo, hi = keep
        nx0, ny0 = min(nx0, lo[0]), min(ny0, lo[1])
        nx1, ny1 = max(nx1, hi[0]), max(ny1, hi[1])
    nx0, ny0 = max(0.0, nx0), max(0.0, ny0)
    nx1, ny1 = min(float(width), nx1), min(float(height), ny1)
    if nx1 - nx0 < 8 or ny1 - ny0 < 8:
        return box
    return (float(nx0), float(ny0), float(nx1), float(ny1))


def load_truncated_model(layer):
    """DINOv2-L (HF, sdpa) con i soli primi `layer` blocchi: hidden_states[-1] = uscita del blocco `layer`."""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(HF_NAME, attn_implementation="sdpa")
    model.encoder.layer = model.encoder.layer[:layer]
    return model.eval().to(DEVICE)


@torch.inference_mode()
def tokens_of(model, batch):
    """batch [B,3,H,W] -> token [B, 1+g*g, C] (fp16, cpu) all'uscita dell'ultimo blocco mantenuto."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        out = model(pixel_values=batch.to(DEVICE), output_hidden_states=True).hidden_states[-1]
    return out.half().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--layer", type=int, default=20, help="tieni i token all'uscita di questo blocco (1..23)")
    parser.add_argument("--res", type=int, default=798)
    parser.add_argument("--crops", default="s0.25_t0.15_m0.25_rect", help="nome del set di box della pipeline")
    parser.add_argument("--jitter", type=float, default=0.0, help="copia aumentata: ampiezza spostamento/scala dei box")
    parser.add_argument("--color", type=float, default=0.0, help="copia aumentata: ampiezza variazione colore")
    parser.add_argument("--aug_seed", type=int, default=0)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--out_dir", default=None, help="default: <cache_dir>/tokens")
    args = parser.parse_args()
    augmented = args.jitter > 0 or args.color > 0
    if augmented and args.split != "train":
        raise SystemExit("le copie aumentate servono solo per il train")

    box_path = os.path.join(args.cache_dir, "boxes", f"{args.split}_{args.crops}.json")
    if not os.path.exists(box_path):
        raise FileNotFoundError(f"box mancanti: {box_path} (collega cache/boxes ai box del dataset; "
                                f"questo script non li ricalcola)")
    boxes = json.load(open(box_path))
    queries = pd.read_csv(os.path.join(args.data_dir, f"{args.split}.csv"))
    pairs = {p["pair_id"]: p for p in
             json.load(open(os.path.join(args.data_dir, f"{args.split}_pairs.json")))["pairs"]}
    pair_ids = list(dict.fromkeys(queries["pair_id"]))

    name = f"{args.split}_L{args.layer}_{args.crops}" + (f"_aug{args.aug_seed}" if augmented else "")
    out_dir = os.path.join(args.out_dir or os.path.join(args.cache_dir, "tokens"), name)
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    json.dump({"layer": args.layer, "res": args.res, "crops": args.crops, "model": HF_NAME,
               "jitter": args.jitter, "color": args.color, "aug_seed": args.aug_seed},
              open(os.path.join(out_dir, "meta.json"), "w"))
    print(f"{len(pair_ids)} coppie -> {out_dir}  (~{len(pair_ids) * 26 / 1000:.1f} GB)")

    model = None
    start = time.time()
    for n, pair_id in enumerate(tqdm(pair_ids, desc=f"token {name}")):
        path = os.path.join(out_dir, f"{pair_id}.pt")
        if pair_id in index and os.path.exists(path):
            continue
        if model is None:
            model = load_truncated_model(args.layer)
        meta = pairs[pair_id]
        ss, ts = tuple(meta["source_size"]), tuple(meta["target_size"])
        box = boxes[pair_id]
        sbox, tbox = (box["source_box"], box["target_box"]) if box["target_box"] is not None else (None, None)
        color_s = color_t = None
        if augmented:
            rng = np.random.default_rng([args.aug_seed, n])
            if sbox is not None and args.jitter > 0:
                keypoints = np.asarray(meta["source_xy"], dtype=np.float64)
                sbox = jitter_box(sbox, ss, rng, args.jitter, keep=(keypoints.min(0), keypoints.max(0)))
                tbox = jitter_box(tbox, ts, rng, args.jitter)
            if args.color > 0:
                color_s, color_t = [tuple(rng.uniform(1 - args.color, 1 + args.color, 3)) for _ in range(2)]
        xs, rs = crop_resize(load_image(os.path.join(args.data_dir, meta["source_image"])), sbox, args.res, color_s)
        xt, rt = crop_resize(load_image(os.path.join(args.data_dir, meta["target_image"])), tbox, args.res, color_t)
        out = tokens_of(model, torch.stack([xs, xs.flip(-1), xt, xt.flip(-1)]))
        torch.save({"s_o": out[0].clone(), "s_f": out[1].clone(), "t_o": out[2].clone(), "t_f": out[3].clone(),
                    "rs": tuple(int(v) for v in rs), "rt": tuple(int(v) for v in rt)}, path)
        index[pair_id] = {"rs": [int(v) for v in rs], "rt": [int(v) for v in rt]}
        if n % 20 == 0:
            json.dump(index, open(index_path, "w"))
    json.dump(index, open(index_path, "w"))
    print(f"fatto: {len(index)} coppie in {time.time() - start:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
