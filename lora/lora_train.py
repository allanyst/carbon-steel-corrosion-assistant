"""LoRA fine-tuning of Qwen3-0.6B for the extraction task (message -> JSON), on CPU.

Run in the background so it survives a closed browser tab, for example:
    nohup python lora_train.py --data DIR --qwen DIR --out DIR > train.log 2>&1 &
The log has one JSON object per line (step, loss, seconds per step, validation loss).
"""
import argparse
import json
import math
import random
import resource
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Short instruction used for training and for inference with the adapter (no worked examples needed)
SYSTEM = ("Extract the site facts from the engineer's message as one JSON object with the keys location, "
          "temperature_c, rh_pct, so2_mg_m2_d, cl_mg_m2_d, environment (rural, urban, industrial or marine) "
          "and distance_to_sea (as written, such as \"200 m\"). Use null for anything the message does not state.")


def prompt_ids(tok, message):
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def encode(tok, row):
    p = prompt_ids(tok, row["message"])
    a = tok(json.dumps(row["json"], ensure_ascii=False) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a                 # loss only on the answer tokens


def batches(rows, bs, pad_id):
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        n = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), n), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), n), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, (x, y) in enumerate(chunk):
            ids[j, :len(x)], lab[j, :len(y)], att[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids, att, lab


def answer_loss(model, ids, att, lab):
    """Mean cross-entropy over the answer tokens, with logits computed ONLY at those positions.

    The standard call (model(..., labels=...)) builds logits for every position: 4 x 239 x 151,936 floats,
    about 0.6 GB, plus copies for the softmax and its gradient. The prompt positions are thrown away by the
    -100 labels anyway, so here the hidden states are taken first and only the ~40 answer positions per
    message go through lm_head. Same loss value, a few GB less memory."""
    core = model.get_base_model()                    # Qwen3ForCausalLM with the LoRA layers injected
    h = core.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]                                  # position t predicts token t+1
    keep = tgt != -100
    logits = core.lm_head(h[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[keep])


def peak_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)   # Linux: KiB


def log(f, **kw):
    f.write(json.dumps(kw) + "\n")
    f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke test)")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--bf16", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (less memory, ~30 % slower)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    random.seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.jsonl", "w")

    flags = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    bf16 = a.bf16 == "yes" or (a.bf16 == "auto" and ("amx_bf16" in flags or "avx512_bf16" in flags))

    tok = AutoTokenizer.from_pretrained(a.qwen)
    model = AutoModelForCausalLM.from_pretrained(a.qwen, dtype=torch.float32)
    model.config.use_cache = False
    if a.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())

    read = lambda name: [json.loads(l) for l in open(Path(a.data) / name, encoding="utf-8")]
    train = [encode(tok, r) for r in read("train.jsonl")]
    val = [encode(tok, r) for r in read("val.jsonl")]
    steps_per_epoch = math.ceil(len(train) / a.bs)
    total = a.max_steps or a.epochs * steps_per_epoch
    warmup = max(1, int(0.06 * total))
    log(logf, event="start", trainable=trainable, total=total_p, train=len(train), val=len(val), steps=total,
        bf16=bf16, max_len=max(len(x) for x, _ in train), threads=a.threads, checkpointing=a.checkpointing,
        peak_gb=peak_gb())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.1, 1 - (s - warmup) / max(1, total - warmup)))
    ctx = (lambda: torch.autocast("cpu", dtype=torch.bfloat16)) if bf16 else (lambda: torch.autocast("cpu", enabled=False))

    def val_loss():
        model.eval()
        losses = []
        with torch.no_grad(), ctx():
            for ids, att, lab in batches(val, a.bs, tok.pad_token_id):
                losses.append(answer_loss(model, ids, att, lab).item())
        model.train()
        return sum(losses) / len(losses)

    step, t_start = 0, time.time()
    model.train()
    for epoch in range(1, a.epochs + 1):
        random.shuffle(train)
        for ids, att, lab in batches(train, a.bs, tok.pad_token_id):
            t0 = time.time()
            with ctx():
                loss = answer_loss(model, ids, att, lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            log(logf, event="step", step=step, epoch=epoch, loss=round(loss.item(), 4),
                lr=round(sched.get_last_lr()[0], 7), sec=round(time.time() - t0, 2),
                elapsed_min=round((time.time() - t_start) / 60, 1), peak_gb=peak_gb())
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
        log(logf, event="epoch", epoch=epoch, val_loss=round(val_loss(), 4))
        model.save_pretrained(out / f"epoch{epoch}")
    model.save_pretrained(out / "final")
    log(logf, event="done", steps=step, minutes=round((time.time() - t_start) / 60, 1))


if __name__ == "__main__":
    main()
