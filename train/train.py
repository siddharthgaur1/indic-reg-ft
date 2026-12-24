"""
LoRA / QLoRA fine-tune on instruction pairs.

    python data/synthetic.py
    python train/train.py --config config.cpu.yaml --data data/synthetic/train.jsonl --out adapters/synthetic-0.5b

    python data/preprocess.py                                    # once gold train labels exist
    python train/train.py --config config.yaml --data data/processed/train.jsonl --out adapters/gold-1.5b

Trains on human labels or on synthetic orders, never on a mix and never on model
output. The source is written to `run.json` next to the adapter, and evaluation
reports it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "data")]
from preprocess import to_pair  # noqa: E402
from prompting import messages  # noqa: E402

IGNORE = -100
ALLOWED_SOURCES = ("human", "synthetic")


def load_pairs(path: Path, max_chars: int) -> tuple[list[dict], str]:
    """Pairs and their single label source. Accepts preprocessed pairs or raw records."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    sources = {r.get("label_source", "human") for r in rows}
    if len(sources) != 1 or not sources <= set(ALLOWED_SOURCES):
        raise ValueError(f"train on one of {ALLOWED_SOURCES}, not {sorted(sources)}")
    return [r if "instruction" in r else to_pair("t1_extraction", r, max_chars) for r in rows], sources.pop()


def encode(tokenizer, pair: dict, max_length: int) -> dict | None:
    """Token ids with the prompt masked out of the loss. None when it does not fit.

    Too-long pairs are dropped, not cut: a cut answer teaches invalid JSON.
    """
    prompt = tokenizer.apply_chat_template(messages(pair), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(pair["output"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > max_length:
        return None
    return {"input_ids": prompt_ids + answer_ids, "labels": [IGNORE] * len(prompt_ids) + answer_ids}


def collate(batch: list[dict], pad_id: int) -> dict:
    """Left-padded, so every answer sits at the end of its row.

    The model then only needs to compute logits for the last `logits_to_keep`
    positions. Scoring a 150k-token vocabulary at every prompt position took
    7 GB for a batch of four.
    """
    import torch

    width = max(len(b["input_ids"]) for b in batch)
    keep = max(sum(x != IGNORE for x in b["labels"]) for b in batch) + 1

    def pad(key, value):
        return torch.tensor([[value] * (width - len(b[key])) + b[key] for b in batch])

    mask = torch.tensor([[0] * (width - len(b["input_ids"])) + [1] * len(b["input_ids"]) for b in batch])
    return {"input_ids": pad("input_ids", pad_id), "attention_mask": mask,
            "labels": pad("labels", IGNORE)[:, -keep:], "logits_to_keep": keep}


def load_model(cfg: dict, base: str):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    lora = cfg["lora"]
    kwargs = {"dtype": torch.bfloat16}
    if not Path(base).exists():
        kwargs["revision"] = cfg.get("revision", "main")
    if lora["load_in_4bit"]:
        if not torch.cuda.is_available():
            raise SystemExit("load_in_4bit needs a GPU - use config.cpu.yaml on a CPU")
        kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    if lora["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    for p in model.parameters():  # bf16 weights lose small optimiser updates
        if p.requires_grad:
            p.data = p.data.float()
    return model


def train(cfg: dict, pairs: list[dict], source: str, out: Path, base: str | None = None) -> dict:
    import torch
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    base = base or cfg["base_model"]
    t = cfg["training"]
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(
        base, **({} if Path(base).exists() else {"revision": cfg.get("revision", "main")}))
    encoded = [e for p in pairs if (e := encode(tokenizer, p, t["max_seq_length"]))]
    if not encoded:
        raise ValueError("every pair is longer than max_seq_length")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = load_model(cfg, base)
    device = next(model.parameters()).device
    accumulate, size = t["gradient_accumulation_steps"], t["per_device_train_batch_size"]
    batches = math.ceil(len(encoded) / size)
    steps = math.ceil(batches / accumulate) * t["num_train_epochs"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["learning_rate"])
    schedule = get_cosine_schedule_with_warmup(optimizer, int(steps * t["warmup_ratio"]), steps)

    model.train()
    log, step, running, started = [], 0, [], time.perf_counter()
    for epoch in range(t["num_train_epochs"]):
        random.shuffle(encoded)
        for i in range(batches):
            batch = {k: v.to(device) if hasattr(v, "to") else v
                     for k, v in collate(encoded[i * size:(i + 1) * size], pad_id).items()}
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = model(**batch).loss
            (loss / accumulate).backward()
            running.append(loss.item())
            if (i + 1) % accumulate and i + 1 != batches:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 10 == 0 or step == steps:
                log.append({"step": step, "loss": round(sum(running) / len(running), 4)})
                print(f"step {step}/{steps}  epoch {epoch + 1}  loss {log[-1]['loss']:.4f}  "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
                running = []

    out.mkdir(parents=True, exist_ok=True)
    # Record the published model, not a local copy it was loaded from.
    peft_config = model.peft_config["default"]
    peft_config.base_model_name_or_path, peft_config.revision = cfg["base_model"], cfg.get("revision", "main")
    model.save_pretrained(out)
    run = {"base_model": cfg["base_model"], "revision": cfg.get("revision", "main"), "label_source": source,
           "pairs": len(encoded), "dropped_too_long": len(pairs) - len(encoded), "steps": steps,
           "seconds": round(time.perf_counter() - started), "device": str(device), "config": cfg, "loss": log}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "train.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", help="local directory holding the base model, instead of downloading it")
    ap.add_argument("--limit", type=int, help="use only the first N pairs")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not args.data.exists():
        print(f"{args.data} not found - run data/synthetic.py or data/preprocess.py first", file=sys.stderr)
        return 1
    try:
        pairs, source = load_pairs(args.data, cfg["data"]["max_chars"])
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    run = train(cfg, pairs[:args.limit], source, args.out, args.base)
    print(f"{run['pairs']} {source} pairs, {run['steps']} steps, {run['seconds']}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
