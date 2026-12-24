"""
Turn indic-reg-bench eval records into instruction-tuning pairs.

    python data/preprocess.py                    # data/raw/<split>/*.jsonl -> data/processed/<split>.jsonl
    python data/preprocess.py --allow-silver     # also keep model-labelled records (stamped, not a result)

Input records are what the benchmark's `scripts/build_eval_set.py` writes:
`{id, text, gold, label_source, question?, span?}`. Output rows:
`{instruction, input, output, id, task, label_source, truncated}`.

Gold only by default. Silver labels are llama3.2 output; training on them and
scoring against them measures agreement with llama3.2, not reading.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

from indic_reg_bench.evaluate import ATTRIBUTION_LABELS
from indic_reg_bench.scoring import ABSTAIN

ROOT = Path(__file__).resolve().parent.parent
HUMAN = "human"

INSTRUCTIONS = {
    "t1_extraction": "Extract every noticee with their penalty in rupees and charging section, the violated "
                     "provisions, the penalty type and the total penalty from this SEBI adjudication order. "
                     "Answer with JSON only: "
                     '{"noticees": [{"name": str, "penalty_inr": int or null, "charging_section": str or null}], '
                     '"violated_provisions": [str], "penalty_type": "monetary" or "none" or "debarment" or "warning" '
                     'or "other", "total_penalty_inr": int}. One noticees entry per (noticee, penalty, section).',
    "t2_charging_section": "Which charging section of the SEBI Act does this SEBI adjudication order proceed under?",
    "t3_numeric": "Answer the question about this SEBI adjudication order with a single integer amount in "
                  "rupees or an ISO date.",
    "t4_abstention": f"Answer the question from this SEBI adjudication order. If the order does not contain the "
                     f"answer, reply exactly `{ABSTAIN}`.",
    "t5_attribution": "Classify the highlighted currency amount in this SEBI adjudication order as one of: "
                      + ", ".join(ATTRIBUTION_LABELS) + ".",
}

# PDF extraction leaves these in SEBI text; none of them carry meaning.
_INVISIBLE = dict.fromkeys(map(ord, "­​‌‍﻿"))


def clean_text(text: str) -> str:
    """Normalise pdfplumber output without touching what labels are matched against.

    NFKC folds ligatures (`ﬁ`) and no-break spaces; curly apostrophes in names
    (`Investor’s`) survive it, which matters because gold names keep them.
    Hyphenated line breaks are left alone: `15-I` and `2024-25` are real.
    """
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def excerpt(text: str, max_chars: int, span: str | None = None) -> tuple[str, bool]:
    """Fit an order into the context budget. Returns (excerpt, truncated).

    With a span (T5): a window centred on its first occurrence, so the thing
    being classified is always in view. Without: head (noticee block) + tail
    (operative order, where penalties are imposed).
    """
    # ponytail: head+tail loses mid-document penalty tables and findings; upgrade to
    # section-aware selection of the "ORDER" block if gold shows answers falling out.
    if len(text) <= max_chars:
        return text, False
    if span is not None:
        i = text.find(span)
        if i < 0:
            raise ValueError("span not found in text")
        start = max(0, min(i + len(span) // 2 - max_chars // 2, len(text) - max_chars))
        return text[start:start + max_chars], True
    sep = "\n[...]\n"
    head = (max_chars - len(sep)) // 3
    tail = max_chars - len(sep) - head
    return text[:head] + sep + text[-tail:], True


def to_pair(task: str, rec: dict, max_chars: int) -> dict:
    """One benchmark record -> one instruction pair. Raises ValueError on a bad record."""
    if task not in INSTRUCTIONS:
        raise ValueError(f"unknown task {task!r}")
    for key in ("id", "text", "gold"):
        if rec.get(key) in (None, "", [], {}):
            raise ValueError(f"missing {key}")
    text = clean_text(rec["text"])
    if not text:
        raise ValueError("empty text after cleaning")
    gold = rec["gold"]

    span = None
    if task == "t5_attribution":
        if gold not in ATTRIBUTION_LABELS:
            raise ValueError(f"unknown attribution label {gold!r}")
        span = clean_text(rec.get("span") or "")
        if not span:
            raise ValueError("missing span")
    body, truncated = excerpt(text, max_chars, span)

    if task in ("t3_numeric", "t4_abstention"):
        question = (rec.get("question") or "").strip()
        if not question:
            raise ValueError("missing question")
        body = f"Question: {question}\n\n{body}"
    elif span is not None:
        body = f"Amount: {span}\n\n{body}"

    if isinstance(gold, bool):  # bool is an int; a True penalty is a labelling bug
        raise ValueError("boolean gold")
    output = gold if isinstance(gold, str) else json.dumps(gold, ensure_ascii=False)
    return {"instruction": INSTRUCTIONS[task], "input": body, "output": output, "id": rec["id"],
            "task": task, "label_source": rec.get("label_source", HUMAN), "truncated": truncated}


def build(raw_dir: Path, max_chars: int, allow_silver: bool = False) -> tuple[dict[str, list[dict]], dict]:
    """Read raw/<split>/<task>.jsonl. Returns ({split: pairs}, skip reasons -> count)."""
    out: dict[str, list[dict]] = {}
    skipped: dict[str, int] = {}
    ids: dict[str, set] = {}
    for path in sorted(raw_dir.glob("*/t*_*.jsonl")):
        split, task = path.parent.name, path.stem
        seen = set()
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("label_source", HUMAN) != HUMAN and not allow_silver:
                    raise ValueError("silver label")
                # T4/T5 hold several questions/spans per order; the key is the whole input.
                key = (rec.get("id"), rec.get("question"), rec.get("span"))
                if key in seen:
                    raise ValueError("duplicate")
                pair = to_pair(task, rec, max_chars)
            except (ValueError, json.JSONDecodeError) as e:
                reason = f"{path.parent.name}/{task}: {e}"
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            seen.add(key)
            ids.setdefault(split, set()).add(pair["id"])
            out.setdefault(split, []).append(pair)

    leaked = ids.get("train", set()) & ids.get("test", set())
    if leaked:
        raise ValueError(f"{len(leaked)} order ids in both train and test, e.g. {sorted(leaked)[0]}")
    return out, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    # ~3.5 chars/token for English legal text leaves room for instruction + answer in 1024 tokens.
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--allow-silver", action="store_true")
    args = ap.parse_args()

    splits, skipped = build(args.raw, args.max_chars, args.allow_silver)
    for reason, n in sorted(skipped.items()):
        print(f"skipped {n:>5}  {reason}", file=sys.stderr)
    if not splits:
        print(f"no usable records under {args.raw} - run data/download.py first", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for split, pairs in splits.items():
        path = args.out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        silver = sum(p["label_source"] != HUMAN for p in pairs)
        trunc = sum(p["truncated"] for p in pairs)
        print(f"{split}: {len(pairs)} pairs ({silver} silver, {trunc} truncated) -> {path}")
    if any(p["label_source"] != HUMAN for ps in splits.values() for p in ps):
        print("!! contains silver labels - nothing trained or scored on this is a result", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
