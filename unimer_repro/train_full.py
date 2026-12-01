"""Entraînement « pleine échelle » (protocole proche de l'article), sans toucher à train.py.

Ajouts par rapport à train.py : jeux JSONL normalisés, troncature à gauche, poolings du tableau 10
(prototype / multihead / anchored / mean), accumulation de gradient, LoRA sur attention+FFN,
évaluation périodique sur le DEV avec patience et rechargement du meilleur état, logits sauvegardés.

Exemple :
    python -m unimer_repro.train_full --dataset meld --model google/gemma-3-1b-it --pooling prototype --seed 42
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import LABELS, ROOT
from .data_ext import build_split
from .loss_metrics import UniMERLoss, effective_number_weights, scores
from .model_ext import EmotionClassifierExt
from .train import pick_device, set_seed

LORA_TARGETS = {"attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def load_text_backbone(name: str, dtype):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(name, dtype=dtype, attn_implementation="eager")
    if hasattr(model, "language_model"):          # Gemma-3 ≥ 4B : modèle multimodal, on garde le texte seul
        model = model.language_model
    cfg = model.config
    hidden = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size
    return tok, model, hidden


def make_batches(tok, texts, labels, bs, max_len, rng, shuffle=True, bucket=True):
    idx = np.arange(len(texts))
    if shuffle:
        rng.shuffle(idx)
    if bucket:  # tri par longueur à l'intérieur de blocs de 50 lots : moins de remplissage, ordre toujours aléatoire
        lens = np.array([len(t) for t in texts])
        chunk = bs * 50
        idx = np.concatenate([c[np.argsort(lens[c])] for c in np.array_split(idx, max(1, len(idx) // chunk))])
        groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        if shuffle:
            rng.shuffle(groups)
    else:
        groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    for b in groups:
        enc = tok([texts[j] for j in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield b, enc["input_ids"], enc["attention_mask"], torch.as_tensor(labels[b])


@torch.no_grad()
def predict(model, tok, texts, labels, max_len, device, bs=16):
    model.eval()
    order = np.argsort([len(t) for t in texts])
    logits = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        enc = tok([texts[j] for j in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        logits[b] = out.float().cpu().numpy()
    model.train()
    return logits


def run(a) -> dict:
    set_seed(a.seed)
    device = pick_device(a.device)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    t0 = time.time()

    tr_x, tr_y, _ = build_split(a.dataset, "train", a.context, a.speaker)
    dv_x, dv_y, _ = build_split(a.dataset, "dev", a.context, a.speaker)
    te_x, te_y, te_rows = build_split(a.dataset, "test", a.context, a.speaker)
    if a.max_train:
        sel = np.random.default_rng(a.seed).permutation(len(tr_x))[:a.max_train]
        tr_x, tr_y = [tr_x[i] for i in sel], tr_y[sel]
    counts = np.bincount(tr_y, minlength=len(LABELS))

    tok, base, hidden = load_text_backbone(a.model, dtype)
    tok.truncation_side = a.truncation_side
    tok.padding_side = "right"
    n_trunc = sum(len(x) > a.max_len for x in tok(te_x)["input_ids"])

    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup
    if a.grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    bb = get_peft_model(base, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none",
                                         target_modules=LORA_TARGETS[a.lora_targets]))
    model = EmotionClassifierExt(bb, hidden, len(LABELS), a.pooling, proj_dim=a.proj_dim,
                                 mlp_hidden=a.mlp_hidden, xavier=a.xavier).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    n_pool = sum(p.numel() for p in model.pool.parameters()) + sum(p.numel() for p in model.head.parameters())

    w = effective_number_weights(counts, a.beta) if a.class_weights else None
    crit = UniMERLoss(w, smoothing=a.smoothing, lambda_kl=a.lambda_kl).to(device)
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
    micro_per_epoch = (len(tr_x) + a.micro_batch - 1) // a.micro_batch
    opt_steps = a.epochs * ((micro_per_epoch + a.grad_accum - 1) // a.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, int(a.warmup * opt_steps), opt_steps)

    rng = np.random.default_rng(a.seed)
    hist, best = [], {"dev_mf1": -1.0, "step": 0, "state": None}
    bad, step, micro, stop = 0, 0, 0, False

    def evaluate():
        nonlocal bad, stop
        lg = predict(model, tok, dv_x, dv_y, a.max_len, device)
        s = scores(dv_y, lg.argmax(1))
        hist.append({"step": step, "dev_acc": s["acc"], "dev_wf1": s["wf1"], "dev_mf1": s["mf1"],
                     "t": time.time() - t0})
        print(f"  [éval] pas {step}/{opt_steps} dev mF1={s['mf1']:.4f} acc={s['acc']:.4f} t={time.time() - t0:.0f}s",
              flush=True)
        if s["mf1"] > best["dev_mf1"]:
            best.update(dev_mf1=s["mf1"], step=step,
                        state={k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad})
            bad = 0
        else:
            bad += 1
            if bad >= a.patience:
                stop = True

    model.train()
    for ep in range(a.epochs):
        run_loss = 0.0
        for _, ids, mask, y in make_batches(tok, tr_x, tr_y, a.micro_batch, a.max_len, rng):
            logits, _ = model(ids.to(device), mask.to(device))
            loss = crit(logits, y.to(device)) / a.grad_accum
            loss.backward()
            run_loss += loss.item()
            micro += 1
            if micro % a.grad_accum == 0 or micro == micro_per_epoch * (ep + 1):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    print(f"[{a.pooling} s{a.seed}] ép {ep + 1} pas {step}/{opt_steps} perte={run_loss / 20:.4f} "
                          f"t={time.time() - t0:.0f}s", flush=True)
                    run_loss = 0.0
                if step % a.eval_every == 0:
                    evaluate()
                    if stop:
                        break
        if stop:
            break
        if step % a.eval_every:   # évaluation de fin d'époque
            evaluate()
            if stop:
                break

    # Rechargement du meilleur état choisi sur le DEV, puis test.
    with torch.no_grad():
        params = dict(model.named_parameters())
        for k, v in best["state"].items():
            params[k].copy_(v.to(device))
    dv_logits = predict(model, tok, dv_x, dv_y, a.max_len, device)
    te_logits = predict(model, tok, te_x, te_y, a.max_len, device)
    pred = te_logits.argmax(1)

    res = {"config": {k: (Path(v).name if k == "out" else v) for k, v in vars(a).items()}, "train_counts": dict(zip(LABELS, counts.tolist())),
           "trainable_params": int(n_train_p), "total_params": int(n_total), "pool_head_params": int(n_pool),
           "test_truncated": int(n_trunc), "best_step": best["step"], "opt_steps_planned": opt_steps,
           "steps_done": step, "history": hist, "dev": scores(dv_y, dv_logits.argmax(1)),
           **scores(te_y, pred), "y_true": te_y.tolist(), "y_pred": pred.tolist(),
           "test_logits": np.round(te_logits, 4).tolist(),
           "test_ids": [[r["dialogue_id"], r["utt_idx"]] for r in te_rows],
           "seconds": time.time() - t0, "device": str(device)}
    out = Path(a.out) / f"{a.tag}{a.dataset}_{a.model.split('/')[-1]}_{a.pooling}_s{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    pc = dict(zip(LABELS, np.round(np.array(res["per_class_f1"]) * 100, 1)))
    print(f"==> {out.name} acc={res['acc']:.4f} wF1={res['wf1']:.4f} mF1={res['mf1']:.4f} "
          f"fear={pc['fear']} disgust={pc['disgust']} best_step={best['step']} ({res['seconds']:.0f}s)", flush=True)
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="meld")
    p.add_argument("--model", default="google/gemma-3-1b-it")
    p.add_argument("--pooling", default="prototype", choices=["mean", "prototype", "multihead", "anchored"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--context", type=int, default=40)
    p.add_argument("--speaker", action="store_true")
    p.add_argument("--max-len", type=int, default=320)
    p.add_argument("--truncation-side", default="left", choices=["left", "right"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-targets", default="all", choices=["attn", "all"])
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--mlp-hidden", type=int, default=256)
    p.add_argument("--no-xavier", dest="xavier", action="store_false")
    p.add_argument("--beta", type=float, default=0.9999)
    p.add_argument("--smoothing", type=float, default=0.15)
    p.add_argument("--lambda-kl", type=float, default=0.02)
    p.add_argument("--no-class-weights", dest="class_weights", action="store_false")
    p.add_argument("--eval-every", type=int, default=40, help="pas d'optimisation entre deux évaluations dev")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-train", type=int, default=0, help="limiter le train (chronométrage)")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(ROOT / "results" / "meld_full"))
    p.add_argument("--tag", default="")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
