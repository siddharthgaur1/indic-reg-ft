"""The one prompt and the one output parser that training, evaluation and serving share."""

from __future__ import annotations

import json

from indic_reg_bench.numerals import parse_answer


def messages(pair: dict, examples: list[dict] = ()) -> list[dict]:
    """Chat turns for one instruction pair, after optional worked examples."""
    turns = []
    for p in (*examples, pair):
        turns.append({"role": "user", "content": f"{p['instruction']}\n\n{p['input']}"})
        turns.append({"role": "assistant", "content": p["output"]})
    return turns[:-1]


def _start(raw: str) -> int:
    starts = [i for i in (raw.find("{"), raw.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON in the answer")
    return min(starts)


def in_asked_shape(raw: str) -> bool:
    """Whether the answer is exactly the object asked for. Only a Markdown fence or prose around it is forgiven."""
    try:
        start = _start(raw)
        obj = json.loads(raw[start:raw.rfind("}") + 1])
    except ValueError:
        return False
    return isinstance(obj, dict) and isinstance(obj.get("noticees"), list)


def parse_extraction(raw: str) -> dict:
    """T1 answer from model text. Raises ValueError when there is no JSON in it.

    Lenient about shape, so that scores measure reading and not formatting: the
    untuned model usually returns a bare list of noticees with the order-level
    fields repeated on each row. That is accepted, amounts written as text are
    read, and a missing total is the sum of the rows. `in_asked_shape` reports
    the formatting separately.
    """
    # The first complete value counts; small models sometimes keep writing after it.
    obj, _ = json.JSONDecoder().raw_decode(raw, _start(raw))
    if isinstance(obj, dict) and "noticees" not in obj and "name" in obj:
        obj = [obj]
    if isinstance(obj, list):
        obj = {"noticees": obj}
    rows = obj.get("noticees")
    rows = [r for r in (rows if isinstance(rows, list) else []) if isinstance(r, dict)]

    def order_level(key):
        return obj[key] if key in obj else next((r[key] for r in rows if key in r), None)

    noticees = [{"name": str(r.get("name") or ""), "penalty_inr": parse_answer(r.get("penalty_inr")),
                 "charging_section": r["charging_section"] if isinstance(r.get("charging_section"), str) else None}
                for r in rows]
    provisions, penalty_type = order_level("violated_provisions"), order_level("penalty_type")
    if isinstance(provisions, str):
        provisions = [p.strip() for p in provisions.split(",") if p.strip()]
    total = parse_answer(order_level("total_penalty_inr"))
    return {
        "noticees": noticees,
        "violated_provisions": [str(p) for p in provisions] if isinstance(provisions, list) else [],
        "penalty_type": penalty_type if isinstance(penalty_type, str) else None,
        "total_penalty_inr": sum(n["penalty_inr"] or 0 for n in noticees) if total is None else total,
    }
