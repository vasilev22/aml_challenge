"""
Pipeline completa con fine-tuning degli ultimi blocchi di DINOv2-L (variante di run_best_pipeline.py).

Passi (ognuno si salta da solo se il suo output esiste gia'):

  1. Token       extract_tokens.py: token di ViT-L all'uscita del blocco --layer, train e test
                 (+ --aug_copies copie aumentate del train: box spostati/scalati, colore variato)
  2. Fine-tuning finetune_tail.py: ultimi --blocks blocchi + testa, 5 fold (OOF per il train,
                 media dei 5 modelli per il test)  ->  cache/simmaps/{train,test}_<tag>.pt
  3. Coarse      0.25 x ViT-B + 0.75 x ft   (oppure 0.25 B + 0.375 testa + 0.375 ft con --coarse ft+head)
  4. Refinement  refine_points.py (finestra 40%, 448px, ViT-B e ViT-L)
  5. Finale      0.75 x ViT-B + 0.25 x ViT-L, alpha 0.6, finestra r=2 t=0.03
                 -> scrive DUE csv: <out>_coarse.csv (senza refinement) e <out>.csv (con refinement)

Esempi (dalla radice del repo, con cache/boxes collegata ai box del dataset)
  # come l'ultimo run (OOF 0.6433): 4 blocchi, 5 epoche
  python experiments/run_ft_pipeline.py --cache_ds /kaggle/input/datasets/axelromanelli/cache-advml/cache

  # piu' allenamento: 8 blocchi, 6 epoche, 1 copia aumentata
  python experiments/run_ft_pipeline.py --cache_ds ... --blocks 8 --epochs 6 --aug_copies 1 --tag ft8_aug1

  # token gia' salvati in un dataset (sola lettura) e copie aumentate nuove in cache/tokens
  python experiments/run_ft_pipeline.py --cache_ds ... --tokens_ro /kaggle/input/.../tokens --aug_copies 1

  # vedere i comandi senza eseguirli
  python experiments/run_ft_pipeline.py --cache_ds ... --dry

Attenzione: ogni copia aumentata del train pesa ~10 GB su disco e moltiplica il tempo di ogni epoca.
"""

import os
import sys
import json
import shlex
import argparse
import subprocess

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_maps import load_maps, blend, predict, target_array, errors  # noqa: E402

PY = sys.executable
C = "s0.25_t0.15_m0.25_rect"
SM = "cache/simmaps"
REFINE = {"dinov2_vitb14": 0.75, "dinov2_vitl14_hf": 0.25}
ALPHA, METHOD = 0.6, ("window", 2, 0.03)
DRY = False


def run(name, outputs, cmd):
    if outputs and all(os.path.exists(o) for o in outputs):
        print(f"[skip] {name} (gia' presente)")
        return
    print(f"[run ] {name}\n       {' '.join(cmd[1:])}", flush=True)
    if not DRY:
        subprocess.run(cmd, check=True)


def tokens_complete(path, n_pairs):
    p = os.path.join(path, "index.json")
    return os.path.exists(p) and len(json.load(open(p))) >= n_pairs


def write_csv(path, ids, P):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame({"id": ids, "prediction": [json.dumps([round(float(x), 2), round(float(y), 2)]) for x, y in P]}) \
        .to_csv(path, index=False)
    print(f"       salvato {path} ({len(P)} righe)")


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_ds", required=True, help="cache del dataset (ViT-B maps, box, testa)")
    ap.add_argument("--tokens_ro", default=None, help="cartella con token gia' estratti (puo' essere in sola lettura); "
                                                      "default: cache/tokens")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--blocks", type=int, default=4, help="ultimi blocchi addestrati (0 = solo testa)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--freeze_epochs", type=int, default=2)
    ap.add_argument("--aug_copies", type=int, default=0, help="copie aumentate del train (~10 GB ciascuna)")
    ap.add_argument("--jitter", type=float, default=0.15)
    ap.add_argument("--color", type=float, default=0.25)
    ap.add_argument("--ft_args", default="", help="argomenti extra per finetune_tail.py, tra virgolette "
                                                  "(es. \"--lr_tail 2e-5 --seed 1 --grad_ckpt\")")
    ap.add_argument("--coarse", choices=["ft", "ft+head"], default="ft")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None, help="prefisso dei csv (default submissions/<tag>)")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    DRY = args.dry

    tag = args.tag or f"ft{args.blocks}_e{args.epochs}" + (f"_aug{args.aug_copies}" if args.aug_copies else "")
    out = args.out or f"submissions/{tag}"
    tok_root = args.tokens_ro or "cache/tokens"
    tr_dir = f"{tok_root}/train_L{args.layer}_{C}"
    te_dir = f"{tok_root}/test_L{args.layer}_{C}"
    aug_dirs = [f"cache/tokens/train_L{args.layer}_{C}_aug{i}" for i in range(1, args.aug_copies + 1)]

    n_tr = len(set(pd.read_csv("data/train.csv").pair_id))
    n_te = len(set(pd.read_csv("data/test.csv").pair_id))
    box_ok = os.path.exists(f"cache/boxes/train_{C}.json")
    if not box_ok and not DRY:
        raise SystemExit("cache/boxes non punta ai box del dataset (ln -s <dataset>/cache/boxes cache/boxes)")

    # 1. token
    for split, d, n in (("train", tr_dir, n_tr), ("test", te_dir, n_te)):
        if tokens_complete(d, n):
            print(f"[skip] token {split} ({d})")
        else:
            cmd = [PY, "experiments/extract_tokens.py", "--split", split, "--layer", str(args.layer),
                   "--out_dir", os.path.dirname(d)]
            run(f"1. token {split}", [], cmd)
    for i, d in enumerate(aug_dirs, 1):
        if tokens_complete(d, n_tr):
            print(f"[skip] token aumentati {i} ({d})")
        else:
            run(f"1. token aumentati {i}", [], [PY, "experiments/extract_tokens.py", "--split", "train",
                "--layer", str(args.layer), "--jitter", str(args.jitter), "--color", str(args.color),
                "--aug_seed", str(i), "--out_dir", "cache/tokens"])

    # 2. fine-tuning
    ft_train, ft_test = f"{SM}/train_{tag}.pt", f"{SM}/test_{tag}.pt"
    cmd = [PY, "experiments/finetune_tail.py", "--tokens", tr_dir, "--tokens_test", te_dir,
           "--train_blocks", str(args.blocks), "--epochs", str(args.epochs),
           "--freeze_epochs", str(args.freeze_epochs), "--tag", tag]
    if aug_dirs:
        cmd += ["--aug_tokens", *aug_dirs]
    cmd += shlex.split(args.ft_args)
    run("2. fine-tuning (5 fold)", [ft_train, ft_test], cmd)

    # 3. coarse
    vitb = f"{args.cache_ds}/simmaps/train_dinov2_vitb14_798_fp16_{C}.pt"
    head = f"{args.cache_ds}/simmaps/train_head_conv_h384_o256_nested.pt"
    if args.coarse == "ft":
        coarse = {vitb: 0.25, ft_train: 0.75}
    else:
        coarse = {vitb: 0.25, head: 0.375, ft_train: 0.375}
    name = f"coarse_{tag}"

    # 4. refinement
    refine_maps = [f"{SM}/train_refine_{b}_448_f0.4_{name}.pt" for b in REFINE]
    for s in ("train", "test"):
        for b, o in zip(REFINE, refine_maps):
            run(f"4. refine {b} ({s})", [o.replace("/train_", f"/{s}_")],
                [PY, "experiments/refine_points.py", "--split", s, "--backbone", b,
                 "--maps", *coarse, "--weights", *map(str, coarse.values()), "--alpha", "0.0",
                 "--window", "2", "0.03", "--frac", "0.4", "--res", "448", "--name", name,
                 "--boxes_dir", "cache/boxes"])
    if DRY:
        return

    # 5. finale
    q, t = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    tg, sc = target_array(q), q.scale.to_numpy()
    w = list(coarse.values())
    z, g, r = load_maps(list(coarse), q.id.tolist())
    e = errors(predict(blend(z, g, w, 0.0), r, METHOD), tg, sc)
    print(f"       coarse  OOF PCK@0.10 = {np.mean(e < .1):.4f}")
    z, g, r = load_maps([p.replace("/train_", "/test_") for p in coarse], t.id.tolist())
    write_csv(f"{out}_coarse.csv", t.id, predict(blend(z, g, w, 0.0), r, METHOD))

    wr = list(REFINE.values())
    z, g, r = load_maps(refine_maps, q.id.tolist())
    e = errors(predict(blend(z, g, wr, ALPHA), r, METHOD), tg, sc)
    print(f"       finale  OOF PCK@0.10 = {np.mean(e < .1):.4f}")
    z, g, r = load_maps([p.replace("/train_", "/test_") for p in refine_maps], t.id.tolist())
    write_csv(f"{out}.csv", t.id, predict(blend(z, g, wr, ALPHA), r, METHOD))


if __name__ == "__main__":
    main()
