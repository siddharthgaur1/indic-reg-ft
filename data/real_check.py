"""
Build a check on real orders whose penalty amount can be read without judgement.

    python data/real_check.py --bench ../indic-reg-bench     # -> data/real_check/orders.jsonl

There are no gold labels, so nothing here is a benchmark score. An order enters
only if its last 3,000 characters hold exactly one imposing phrase ("impose a
penalty of <amount> (Rupees <words>)"), the words state the same amount as the
digits, and no other penalty is imposed. That makes the total penalty a fact a
regex can establish, and it also makes these the *easy* orders: prose, one
amount. The check asks one question: does what a model learned on synthetic text
survive contact with real text?

Order text is SEBI's and stays local.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

from indic_reg_bench.numerals import CURRENCY, parse_amount, words_to_number

ROOT = Path(__file__).resolve().parent.parent
TAIL = 3000
SOURCE = "regex-located"

_AMOUNT = rf"({CURRENCY}\s*[\d][\d,]*)\s*/?-?\s*\(\s*((?:Rupees|Rs\.?)[^)]{{3,80}})\)"
IMPOSED = re.compile(rf"impos\w*\s+(?:an?\s+|the\s+)?(?:\w+\s+){{0,2}}penalty\s+of\s+{_AMOUNT}", re.I)
ANY_AMOUNT = re.compile(rf"{CURRENCY}\s*[\d][\d,]*", re.I)


def locate(text: str) -> tuple[str, int] | None:
    """(tail of the order, penalty in rupees), or None unless the amount is beyond doubt."""
    tail = re.sub(r"\s+", " ", text)[-TAIL:]
    found = IMPOSED.findall(tail)
    if len(found) != 1:
        return None
    digits, words = found[0]
    amount = parse_amount(digits)
    if not amount or words_to_number(words) != amount:
        return None
    # A second, different amount after the imposing phrase may be another penalty.
    after = tail[IMPOSED.search(tail).start():]
    if any(parse_amount(a) != amount for a in ANY_AMOUNT.findall(after)):
        return None
    return tail, amount


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=ROOT.parent / "indic-reg-bench")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "real_check" / "orders.jsonl")
    args = ap.parse_args()
    db = args.bench / "data" / "corpus.db"
    if not db.exists():
        print(f"{db} not found - run scripts/fetch_orders.py --queue in the benchmark first", file=sys.stderr)
        return 1
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT url, text FROM order_text ORDER BY url").fetchall()
    conn.close()
    kept = [{"id": url, "text": hit[0], "gold": {"total_penalty_inr": hit[1]}, "label_source": SOURCE}
            for url, text in rows if (hit := locate(text or ""))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"{len(kept)} of {len(rows)} orders have one unambiguous penalty -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
