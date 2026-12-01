"""Point d'entrée unique : un run = (backbone, pooling, graine, config) -> results/<run>.json.

Exemples :
    python -m unimer_repro.train --pooling logreg --seed 42
    python -m unimer_repro.train --pooling prototype --seed 123 --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import LABELS, ROOT, meld_split
from .loss_metrics import UniMERLoss, effective_number_weights, scores
from .model import EmotionClassifier


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_backbone(model_name: str, dtype=torch.float32):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(model_name, dtype=dtype, attn_implementation="eager")
    hidden = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    return tok, model, hidden


def batches(tok, texts, labels, bs, max_len, shuffle, rng):
    idx = np.arange(len(texts))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        enc = tok([texts[j] for j in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield enc["input_ids"], enc["attention_mask"], torch.as_tensor(labels[b])


@torch.no_grad()
def embed_mean(model, tok, texts, max_len, device, bs=16):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        H = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((H * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.vstack(out)


def run(args) -> dict:
    set_seed(args.seed)
    device = pick_device(args.device)
    t0 = time.time()

    tr_x, tr_y, _ = meld_split("train", args.n_train, args.context, seed=args.subset_seed, with_speaker=args.speaker)
    te_x, te_y, te_df = meld_split("test", args.n_test, args.context, seed=args.subset_seed, with_speaker=args.speaker)
    counts = np.bincount(tr_y, minlength=len(LABELS))

    tok, base, hidden = load_backbone(args.model)
    info = {"train_counts": dict(zip(LABELS, counts.tolist())),
            "test_counts": dict(zip(LABELS, np.bincount(te_y, minlength=len(LABELS)).tolist()))}

    if args.pooling == "logreg":
        # Étape 3 de l'énoncé : modèle gelé + régression logistique, sans pondération des classes.
        from sklearn.linear_model import LogisticRegression
        base.to(device)
        Xtr = embed_mean(base, tok, tr_x, args.max_len, device)
        Xte = embed_mean(base, tok, te_x, args.max_len, device)
        clf = LogisticRegression(max_iter=2000, random_state=args.seed).fit(Xtr, tr_y)
        pred = clf.predict(Xte)
        info["trainable_params"] = int(clf.coef_.size + clf.intercept_.size)
    else:
        from peft import LoraConfig, get_peft_model
        from transformers import get_cosine_schedule_with_warmup
        lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        bb = get_peft_model(base, lora)
        model = EmotionClassifier(bb, hidden, len(LABELS), pooling=args.pooling).to(device)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        info.update(trainable_params=int(trainable), total_params=int(total))

        w = effective_number_weights(counts, args.beta) if args.class_weights else None
        info["class_weights"] = None if w is None else dict(zip(LABELS, np.round(w, 4).tolist()))
        crit = UniMERLoss(w, smoothing=args.smoothing, lambda_kl=args.lambda_kl).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        steps = args.epochs * ((len(tr_x) + args.batch - 1) // args.batch)
        sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
        rng = np.random.default_rng(args.seed)
        info["epoch_loss"] = []
        for ep in range(args.epochs):
            model.train()
            tot = 0.0
            for ids, mask, y in batches(tok, tr_x, tr_y, args.batch, args.max_len, True, rng):
                logits, _ = model(ids.to(device), mask.to(device))
                loss = crit(logits, y.to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                tot += loss.item()
            info["epoch_loss"].append(tot)
            print(f"[{args.pooling} s{args.seed}] époque {ep + 1}/{args.epochs} perte={tot:.3f} t={time.time() - t0:.0f}s", flush=True)

        model.eval()
        preds, head_div = [], []
        with torch.no_grad():
            for ids, mask, _ in batches(tok, te_x, te_y, 16, args.max_len, False, rng):
                logits, alpha = model(ids.to(device), mask.to(device))
                preds.append(logits.argmax(-1).cpu().numpy())
                if alpha.size(1) > 1:  # diversité des têtes : écart L1 moyen entre paires de classes
                    a = alpha.cpu()
                    K = a.size(1)
                    d = [(a[:, i] - a[:, j]).abs().sum(-1).mean().item() for i in range(K) for j in range(i + 1, K)]
                    head_div.append(float(np.mean(d)))
        pred = np.concatenate(preds)
        if head_div:
            info["head_diversity_L1"] = float(np.mean(head_div))

    res = {"config": vars(args), **info, **scores(te_y, pred, len(LABELS)),
           "y_true": te_y.tolist(), "y_pred": pred.tolist(),
           "test_index": te_df[["Dialogue_ID", "Utterance_ID"]].values.tolist(),
           "seconds": time.time() - t0, "device": str(device)}
    out = Path(args.out) / f"{args.tag}{args.model.split('/')[-1]}_{args.pooling}_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"==> {out.name} acc={res['acc']:.3f} wF1={res['wf1']:.3f} mF1={res['mf1']:.3f} ({res['seconds']:.0f}s)")
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-3-270m-it")
    p.add_argument("--pooling", default="prototype", choices=["logreg", "mean", "single", "prototype"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subset-seed", type=int, default=42, help="graine du tirage du sous-ensemble (fixe : 42)")
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--context", type=int, default=3)
    p.add_argument("--speaker", action="store_true")
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--beta", type=float, default=0.9999)
    p.add_argument("--smoothing", type=float, default=0.15)
    p.add_argument("--lambda-kl", type=float, default=0.02)
    p.add_argument("--no-class-weights", dest="class_weights", action="store_false")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(ROOT / "results" / "cpu_repro"))
    p.add_argument("--tag", default="")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
