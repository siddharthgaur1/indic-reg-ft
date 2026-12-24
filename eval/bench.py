"""
Run one system over a T1 file and save every prediction.

    python eval/bench.py --system regex --data data/synthetic/test.jsonl
    python eval/bench.py --system base --config config.cpu.yaml --data data/synthetic/test.jsonl
    python eval/bench.py --system base --shots 2 --config config.cpu.yaml --data data/synthetic/test.jsonl
    python eval/bench.py --system adapters/synthetic-0.5b --config config.cpu.yaml --data data/synthetic/test.jsonl

Writes eval/results/<label source>/<system>.jsonl: the model's raw answer, the
parsed prediction and the time taken. `render_results.py` scores those files, so
a scoring change never needs a model run. An answer that is not JSON is an error
and scores as a miss.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "data")]
from preprocess import to_pair  # noqa: E402
from prompting import messages, parse_extraction  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Regex:
    """A floor: the first amount, name and section in the text, whoever they belong to."""

    name = "regex"

    def __init__(self) -> None:
        from indic_reg_bench.numerals import parse_amount
        import re

        self.amount = parse_amount
        self.section = re.compile(r"(?:section|u/s)\s+(15[A-Z]{1,2}(?:\([a-z]\))?)")
        self.person = re.compile(r"in respect of (.+?) in the matter of|Noticee, ([A-Z][^,]+),")

    def answer(self, batch: list[dict]) -> list[str]:
        out = []
        for rec in batch:
            text = rec["text"]
            name, section = self.person.search(text), self.section.search(text)
            amount = self.amount(text)
            out.append(json.dumps({
                "noticees": [{"name": next(g for g in name.groups() if g) if name else "", "penalty_inr": amount,
                              "charging_section": section.group(1) if section else None}],
                "violated_provisions": [], "penalty_type": "monetary" if amount else "none",
                "total_penalty_inr": amount or 0}))
        return out


class LocalModel:
    def __init__(self, cfg: dict, base: str | None, adapter: Path | None, examples: list[dict]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.cfg, self.examples = torch, cfg, examples
        source = base or cfg["base_model"]
        revision = {} if Path(source).exists() else {"revision": cfg.get("revision", "main")}
        self.tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left", **revision)
        self.model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, **revision)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().to(torch.bfloat16)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def answer(self, batch: list[dict]) -> list[str]:
        prompts = []
        for rec in batch:
            pair = to_pair("t1_extraction", rec, self.cfg["data"]["max_chars"])
            prompts.append(self.tokenizer.apply_chat_template(
                messages(pair, self.examples), tokenize=False, add_generation_prompt=True))
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=400, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        return self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def run(system, name: str, records: list[dict], batch_size: int) -> list[dict]:
    rows = []
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        started = time.perf_counter()
        answers = system.answer(batch)
        seconds = (time.perf_counter() - started) / len(batch)
        for rec, raw in zip(batch, answers):
            try:
                prediction, error = parse_extraction(raw), None
            except ValueError as e:
                prediction, error = None, f"{type(e).__name__}: {e}"
            rows.append({"id": rec["id"], "system": name, "prediction": prediction, "error": error,
                         "latency_s": round(seconds, 3), "raw": raw})
        print(f"{name}: {len(rows)}/{len(records)}", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="regex, base, or an adapter directory from train.py")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--base", help="local directory holding the base model")
    ap.add_argument("--shots", type=int, default=0, help="worked examples from --examples to put in the prompt")
    ap.add_argument("--examples", type=Path, default=ROOT / "data" / "synthetic" / "train.jsonl")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    records = read_jsonl(args.data)
    sources = {r.get("label_source", "human") for r in records}
    if len(sources) != 1:
        ap.error(f"{args.data} mixes label sources {sorted(sources)}")
    if args.system == "regex":
        system, name = Regex(), "regex"
    else:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        adapter = None if args.system == "base" else Path(args.system)
        examples = [to_pair("t1_extraction", r, cfg["data"]["max_chars"])
                    for r in read_jsonl(args.examples)[:args.shots]] if args.shots else []
        system = LocalModel(cfg, args.base, adapter, examples)
        name = (adapter.name if adapter else "base") + (f"-{args.shots}shot" if args.shots else "")
    rows = run(system, name, records, args.batch_size)
    path = args.out / sources.pop() / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} predictions, {sum(1 for r in rows if r['error'])} not JSON -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
