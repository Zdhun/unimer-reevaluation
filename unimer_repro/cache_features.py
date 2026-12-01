"""Niveau A (« backbone gelé ») : extrait une fois pour toutes les états cachés de la dernière couche,
token par token, pour un couple (modèle, jeu). Les têtes de pooling sont ensuite entraînées dessus
(train_heads.py), ce qui rend la grille modèles × jeux × groupes × graines faisable sur un Mac.

Stockage « ragged » : feats.npy (N_tokens, d) en float16, offsets.npy (N+1,), labels.npy, meta.jsonl.

Exemple :
    python -m unimer_repro.cache_features --model google/gemma-3-1b-it --dataset meld
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import ROOT
from .data_ext import build_split
from .train import pick_device

CACHE = ROOT / "cache" / "features"
META_KEYS = ["dialogue_id", "utt_idx", "speaker", "speaker_gender", "speaker_age", "movie", "lang"]


def load_backbone(name: str, dtype):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(name, dtype=dtype)
    if hasattr(model, "language_model"):          # Gemma-3 ≥ 4B : on ne garde que la tour texte
        model = model.language_model
    return tok, model.eval()


@torch.no_grad()
def extract(tok, model, texts, max_len, device, bs):
    order = np.argsort([len(t) for t in texts])[::-1]
    chunks, lens = [None] * len(texts), np.zeros(len(texts), dtype=np.int64)
    amax = 0.0
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        enc = tok([texts[j] for j in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        H = model(input_ids=enc["input_ids"].to(device),
                  attention_mask=enc["attention_mask"].to(device)).last_hidden_state.float()
        if not torch.isfinite(H).all():
            raise FloatingPointError("états cachés non finis (dépassement fp16 ?) : relancer avec --dtype bf16 ou fp32")
        amax = max(amax, H.abs().max().item())
        H = H.clamp(-65000, 65000).half().cpu().numpy()
        m = enc["attention_mask"].numpy().astype(bool)
        for r, j in enumerate(b):
            chunks[j] = H[r][m[r]]
            lens[j] = m[r].sum()
    return chunks, lens, amax


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--context", type=int, default=5)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--max-train", type=int, default=0, help="sous-échantillon du train (DailyDialog)")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--dtype", default="fp32", choices=["auto", "fp32", "fp16", "bf16"],
                   help="auto : fp32 si le modèle tient largement en mémoire GPU, sinon fp16")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    device = pick_device(a.device)
    if a.dtype == "auto":
        from huggingface_hub import HfApi
        try:
            n_params = HfApi().model_info(a.model).safetensors.total
        except Exception:  # noqa: BLE001
            n_params = 0
        mem = torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 64e9
        a.dtype = "fp32" if n_params * 4 < 0.6 * mem else "fp16"
        print(f"dtype auto -> {a.dtype} ({n_params / 1e9:.1f} G paramètres)", flush=True)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    tok, model = load_backbone(a.model, dtype)
    model.to(device)
    tok.truncation_side, tok.padding_side = "left", "right"   # l'énoncé cible n'est jamais coupé
    out_root = CACHE / a.model.split("/")[-1] / a.dataset
    for split in ["train", "dev", "test"]:
        out = out_root / split
        if (out / "done").exists():
            print(f"déjà fait : {out}")
            continue
        t0 = time.time()
        texts, labels, rows = build_split(a.dataset, split, a.context)
        if split == "train" and a.max_train and len(texts) > a.max_train:
            sel = np.sort(np.random.default_rng(0).permutation(len(texts))[:a.max_train])
            texts, labels, rows = [texts[i] for i in sel], labels[sel], [rows[i] for i in sel]
        chunks, lens, amax = extract(tok, model, texts, a.max_len, device, a.bs)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "feats.npy", np.concatenate(chunks))
        np.save(out / "offsets.npy", np.concatenate([[0], np.cumsum(lens)]))
        np.save(out / "labels.npy", labels)
        with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r.get(k) for k in META_KEYS}, ensure_ascii=False) + "\n")
        info = {"model": a.model, "dataset": a.dataset, "split": split, "n": len(texts),
                "tokens": int(lens.sum()), "mean_len": float(lens.mean()), "max_abs": amax,
                "truncated": int((lens >= a.max_len).sum()), "context": a.context, "max_len": a.max_len,
                "seconds": time.time() - t0}
        (out / "info.json").write_text(json.dumps(info))
        (out / "done").touch()
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
