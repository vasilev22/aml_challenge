"""
Fine-tuning degli ULTIMI BLOCCHI di DINOv2 ViT-L + testa, a partire dai token salvati da extract_tokens.py.

    token a meta' rete (blocco L) -> ultimi 24-L blocchi (addestrabili) -> LayerNorm -> patch
    -> normalizzazione L2 e media con la versione riflessa (come le feature della pipeline)
    -> testa (Head di train_head.py) -> similarita' coseno -> soft-argmax

Stessa loss, stessi fold per immagine e stessa valutazione di train_head.py. Niente selezione delle epoche:
si addestra un numero FISSO di epoche e si riporta il punteggio dell'ULTIMA (--monitor stampa le epoche
intermedie solo per diagnosi, non per scegliere).

Controllo di coerenza: per ogni fold stampa il PCK delle feature grezze prima di addestrare, che deve
coincidere con la riga "raw on same fold" del log di train_head.py (fold0 .7369, fold1 .5300, fold2 .5280,
fold3 .5980, fold4 .4789 con le feature ViT-L attuali). Con --init_heads stampa anche il PCK iniziale della
testa pre-addestrata.

Esempio pilota (un fold, 4 blocchi):
  python experiments/finetune_tail.py --tokens cache/tokens/train_L20_s0.25_t0.15_m0.25_rect \
      --folds_to_run 1 --epochs 4 --monitor --init_heads cache/heads/head_conv_h384_o256_nested.pt
"""

import os
import sys
import json
import time
import copy
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_head import Head, apply_head, make_folds, build_pairs, sample, pair_loss, pck_of, save_maps  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HF_NAME = "facebook/dinov2-large"


# ============================================================
# MODELLO
# ============================================================

class Tail(nn.Module):
    """Ultimi blocchi del ViT + LayerNorm finale. Ingresso [B, 1+g*g, C] -> uscita [B, C, g, g] (solo patch)."""

    def __init__(self, layers, norm, grad_ckpt=False):
        super().__init__()
        self.layers = layers
        self.norm = norm
        self.grad_ckpt = grad_ckpt

    def forward(self, x):
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                from torch.utils.checkpoint import checkpoint
                out = checkpoint(layer, x, use_reentrant=False)
            else:
                out = layer(x)
            x = out[0] if isinstance(out, (tuple, list)) else out
        x = self.norm(x)[:, 1:]
        b, n, c = x.shape
        g = int(round(n ** 0.5))
        return x.transpose(1, 2).reshape(b, c, g, g)


def build_tail(layer, grad_ckpt):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(HF_NAME, attn_implementation="sdpa")
    layers = nn.ModuleList(list(model.encoder.layer[layer:]))
    return Tail(layers, model.layernorm, grad_ckpt)


def encode(tail, tok):
    """Token di una coppia -> (fs, ft) [C,g,g]: feature L2-normalizzate, media delle versioni normale e riflessa
    (identico a zoom_pipeline.extract_many). Il gradiente passa se tail e' in train e non siamo in no_grad."""
    x = torch.stack([tok["s_o"], tok["s_f"], tok["t_o"], tok["t_f"]]).to(DEVICE).float()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        f = tail(x)
    f = F.normalize(f.float(), dim=1)
    fs = F.normalize(f[0] + f[1].flip(-1), dim=0)
    ft = F.normalize(f[2] + f[3].flip(-1), dim=0)
    return fs, ft


# ============================================================
# DATI
# ============================================================

class TokenStore:
    """Carica i file dei token; ne tiene in RAM fino a max_gb."""

    def __init__(self, max_gb):
        self.cache, self.bytes, self.max = {}, 0, max_gb * 1e9

    def get(self, path):
        tok = self.cache.get(path)
        if tok is None:
            tok = torch.load(path)
            size = sum(v.numel() * v.element_size() for v in tok.values() if torch.is_tensor(v))
            if self.bytes + size <= self.max:
                self.cache[path] = tok
                self.bytes += size
        return tok


def load_items(queries, token_dir, with_targets, aug=False):
    index = json.load(open(os.path.join(token_dir, "index.json")))
    feats = {pid: {"fs": None, "ft": None, "rs": tuple(v["rs"]), "rt": tuple(v["rt"])} for pid, v in index.items()}
    missing = set(queries["pair_id"]) - set(feats)
    if missing:
        raise ValueError(f"{len(missing)} coppie senza token in {token_dir} (es. {sorted(missing)[:3]})")
    items = build_pairs(queries, feats, with_targets)
    for it in items:
        it["path"] = os.path.join(token_dir, f"{it['pair_id']}.pt")
        it["aug"] = aug
    return items


@torch.no_grad()
def similarity_for(models, items, store):
    """{row: (sims [g,g] fp16 cpu, rt)}: media delle mappe di similarita' dei modelli (tail, head)."""
    out = {}
    for tail, head in models:
        tail.eval()
        head.eval()
    for it in items:
        tok = store.get(it["path"])
        total = 0
        for tail, head in models:
            fs, ft = encode(tail, tok)
            h = apply_head(head, torch.stack([fs, ft]), tta=True)
            g = h.shape[-1]
            total = total + (sample(h[0], it["src"].to(DEVICE), it["rs"]) @ h[1].flatten(1)).view(-1, g, g)
        sims = total / len(models)
        for q, row in enumerate(it["rows"]):
            out[int(row)] = (sims[q].half().cpu(), it["rt"])
    return out


@torch.no_grad()
def raw_maps(tail, items, store):
    """Similarita' delle feature della coda SENZA testa (controllo di coerenza con il 'raw' di train_head.py)."""
    out = {}
    tail.eval()
    for it in items:
        fs, ft = encode(tail, store.get(it["path"]))
        g = ft.shape[-1]
        sims = (sample(fs, it["src"].to(DEVICE), it["rs"]) @ ft.flatten(1)).view(-1, g, g)
        for q, row in enumerate(it["rows"]):
            out[int(row)] = (sims[q].half().cpu(), it["rt"])
    return out


# ============================================================
# ADDESTRAMENTO
# ============================================================

def train_fold(tail0, items_tr, items_va, cin, args, fold, init_state, store):
    torch.manual_seed(args.seed + fold)
    rng = np.random.default_rng(args.seed + fold)
    tail = copy.deepcopy(tail0).to(DEVICE)
    head = Head(cin, args.hidden, args.out, args.dropout, "conv").to(DEVICE)
    if init_state is not None:
        head.load_state_dict(init_state)

    blocks = list(tail.layers)[-args.train_blocks:] if args.train_blocks > 0 else []
    for p in tail.parameters():
        p.requires_grad_(False)
    tail_params = [p for m in blocks + ([tail.norm] if args.train_blocks > 0 else []) for p in m.parameters()]
    lr_head = args.lr_head if args.lr_head is not None else (1e-4 if init_state is not None else 1e-3)
    freeze = args.freeze_epochs if args.freeze_epochs is not None else (0 if init_state is not None else 1)
    head_decay = [p for n, p in head.named_parameters() if n != "log_tau"]
    opt = torch.optim.AdamW([
        {"params": tail_params, "lr": args.lr_tail, "weight_decay": args.wd},
        {"params": head_decay, "lr": lr_head, "weight_decay": args.wd},
        {"params": [head.log_tau], "lr": lr_head, "weight_decay": 0.0},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    step = 0

    for epoch in range(args.epochs):
        train_tail = epoch >= freeze
        for p in tail_params:
            p.requires_grad_(train_tail)
        tail.train()
        head.train()
        order = rng.permutation(len(items_tr))
        total, count, t0 = 0.0, 0, time.time()
        opt.zero_grad(set_to_none=True)
        pending = 0
        for i in order:
            it = items_tr[i]
            fs, ft = encode(tail, store.get(it["path"]))
            flip = bool(rng.random() < 0.5) and not args.no_flip
            if flip:
                fs, ft = fs.flip(-1), ft.flip(-1)
            h = head(torch.stack([fs, ft]))
            loss = pair_loss(head, h[0], h[1], it, flip, not args.no_reverse)
            if loss is None:
                continue
            scaler.scale(loss / args.accum).backward()
            total += loss.item()
            count += 1
            pending += 1
            if pending == args.accum:
                warm = min(1.0, (step + 1) / args.warmup)
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * warm
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                pending, step = 0, step + 1
        if pending:   # resto dell'ultima accumulazione
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        msg = (f"  fold {fold} epoch {epoch} loss {total / max(count, 1):.3f} tau {head.log_tau.exp().item():.3f} "
               f"{'(coda congelata) ' if not train_tail else ''}[{time.time() - t0:.0f}s]")
        if args.monitor and items_va:
            msg += f" val PCK@0.10 {pck_of(similarity_for([(tail, head)], items_va, store), items_va):.4f} (solo diagnosi)"
        print(msg, flush=True)
    return tail, head


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", required=True, help="cartella token di train (da extract_tokens.py)")
    parser.add_argument("--aug_tokens", nargs="*", default=[], help="cartelle di copie aumentate (solo training)")
    parser.add_argument("--tokens_test", default=None, help="default: come --tokens con train_ -> test_")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--train_blocks", type=int, default=4, help="quanti degli ultimi blocchi addestrare (0 = solo testa)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4, help="coppie per passo dell'ottimizzatore")
    parser.add_argument("--lr_tail", type=float, default=1e-5)
    parser.add_argument("--lr_head", type=float, default=None, help="default: 1e-3 (testa nuova) o 1e-4 (con --init_heads)")
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--out", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=30, help="passi di riscaldamento del learning rate")
    parser.add_argument("--freeze_epochs", type=int, default=None, help="epoche con la coda congelata (default 0 con --init_heads, altrimenti 1)")
    parser.add_argument("--init_heads", default=None, help="cache/heads/head_*.pt di train_head.py (stessi --folds e --seed)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--folds_to_run", type=int, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_flip", action="store_true")
    parser.add_argument("--no_reverse", action="store_true")
    parser.add_argument("--monitor", action="store_true", help="stampa il PCK sul fold di validazione a ogni epoca (diagnosi)")
    parser.add_argument("--grad_ckpt", action="store_true", help="meno memoria, piu' lento")
    parser.add_argument("--ram_gb", type=float, default=12.0, help="RAM per tenere i token in memoria")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--save_models", action="store_true", help="salva anche i pesi delle code (~200 MB per fold)")
    args = parser.parse_args()

    meta = json.load(open(os.path.join(args.tokens, "meta.json")))
    layer = int(meta["layer"])
    tag = args.tag or f"tail_L{layer}_b{args.train_blocks}_e{args.epochs}" + (f"_aug{len(args.aug_tokens)}" if args.aug_tokens else "")
    start = time.time()

    queries = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    items = load_items(queries, args.tokens, with_targets=True)
    aug_items = []
    for d in args.aug_tokens:
        aug_items += load_items(queries, d, with_targets=True, aug=True)
    fold_of_pair, load = make_folds(queries, args.folds, args.seed)
    print(f"{len(items)} coppie + {len(aug_items)} copie aumentate, blocchi addestrabili {args.train_blocks}, "
          f"fold (query): {load}", flush=True)

    init_states = None
    if args.init_heads:
        init_states = torch.load(args.init_heads, weights_only=False)["states"]
        assert len(init_states) == args.folds, "--init_heads deve avere uno stato per fold"

    store = TokenStore(args.ram_gb)
    tail0 = build_tail(layer, args.grad_ckpt)
    cin = int(tail0.norm.weight.shape[0])
    folds = args.folds_to_run if args.folds_to_run else list(range(args.folds))

    oof, models, scores = {}, [], {}
    for fold in folds:
        tr = [c for c in items + aug_items if fold_of_pair[c["pair_id"]] != fold]
        va = [c for c in items if fold_of_pair[c["pair_id"]] == fold]
        raw0 = pck_of(raw_maps(tail0.to(DEVICE), va, store), va)
        line = f"fold {fold}: feature grezze (coda pre-addestrata, nessuna testa) PCK@0.10 {raw0:.4f}"
        if init_states is not None:
            head0 = Head(cin, args.hidden, args.out, args.dropout, "conv").to(DEVICE)
            head0.load_state_dict(init_states[fold])
            line += f" | testa pre-addestrata, coda intatta {pck_of(similarity_for([(tail0, head0)], va, store), va):.4f}"
        print(line, flush=True)
        tail, head = train_fold(tail0, tr, va, cin, args, fold, None if init_states is None else init_states[fold], store)
        maps = similarity_for([(tail, head)], va, store)
        scores[fold] = pck_of(maps, va)
        print(f"fold {fold}: OUTER PCK@0.10 dopo l'ultima epoca {scores[fold]:.4f}  [{time.time() - start:.0f}s]", flush=True)
        models.append((tail, head))
        oof.update(maps)
        torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

    print("\nPCK per fold:", {k: round(v, 4) for k, v in scores.items()})
    if len(folds) < args.folds:
        print("(non tutti i fold: nessun file di mappe scritto)")
        return
    all_items = items
    print(f"OUT-OF-FOLD PCK@0.10 = {pck_of(oof, all_items):.4f}")
    os.makedirs(os.path.join(args.cache_dir, "simmaps"), exist_ok=True)
    save_maps(os.path.join(args.cache_dir, "simmaps", f"train_{tag}.pt"), queries["id"].tolist(), oof, "train", tag)

    test_dir = args.tokens_test or os.path.join(os.path.dirname(args.tokens.rstrip("/")),
                                                os.path.basename(args.tokens.rstrip("/")).replace("train_", "test_", 1))
    if os.path.exists(os.path.join(test_dir, "index.json")):
        test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
        test_items = load_items(test, test_dir, with_targets=False)
        save_maps(os.path.join(args.cache_dir, "simmaps", f"test_{tag}.pt"), test["id"].tolist(),
                  similarity_for(models, test_items, store), "test", tag)
    else:
        print(f"token di test non trovati in {test_dir}: nessuna mappa di test")
    if args.save_models:
        os.makedirs(os.path.join(args.cache_dir, "heads"), exist_ok=True)
        torch.save({"args": vars(args), "tails": [t.state_dict() for t, _ in models],
                    "heads": [h.state_dict() for _, h in models]},
                   os.path.join(args.cache_dir, "heads", f"{tag}.pt"))
    print(f"fatto in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
