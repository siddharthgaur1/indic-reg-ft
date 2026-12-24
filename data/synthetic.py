"""
Generate synthetic SEBI-style order endings whose T1 answer is known by construction.

    python data/synthetic.py --train 600 --test 120     # -> data/synthetic/{train,test}.jsonl

There are no gold labels to train on yet, and this repo does not train on model
output. Here the answer is chosen first and the text is written around it, so no
model or annotator is involved. Every name is a random combination; no order is real.

The text reproduces the traps documented in the benchmark's annotation
guidelines: a quoted settlement plea or a statutory range before the real
penalty, a running page header in the middle of the operative sentence, `` ` ``
extracted in place of the rupee sign, several penalties on one noticee, tables
flattened by text extraction, and orders that close without a penalty.

Test records use wording, table layouts and name lists that never occur in
train. Scores on them say whether a model learned the task or the templates.
They are still synthetic scores: not a benchmark result, and never comparable
with one. Every record is stamped `label_source: "synthetic"`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "synthetic"
TASK = "t1_extraction"

FIRST = {
    "train": "Aarav Bhavna Chetan Deepa Eshan Farida Gopal Hema Ishaan Jyoti Karan Lata Manoj Neeta Omkar Pooja "
             "Rakesh Sunita Tarun Usha Vikas Yamini".split(),
    "test": "Abhay Bindu Charu Dinesh Ekta Girish Hiral Jatin Kavya Lokesh Mitali Nikhil Prerna Rohan Shalini "
            "Tejas Urvi Vinod".split(),
}
LAST = {
    "train": "Agarwal Bhatt Chopra Desai Fernandes Gupta Iyer Joshi Kulkarni Mehta Nair Patel Reddy Shah Trivedi".split(),
    "test": "Bansal Chawla Dave Ghosh Jain Kapoor Menon Parikh Rao Saxena Thakkar Vora".split(),
}
FIRM = {
    "train": "Amber Bluehill Coral Dhruva Everline Firstlight Greenfield Horizon Indus Jupiter".split(),
    "test": "Kestrel Lotusview Meridian Northgate Orchid Pinnacle Quartz Riverton".split(),
}
FIRM_KIND = {
    "train": ["Traders Private Limited", "Securities Limited", "Finvest Pvt Ltd", "Commodities LLP"],
    "test": ["Broking Private Limited", "Holdings Limited", "Capital Advisors LLP"],
}

# (charging section, provision as an order names it)
VIOLATIONS = [
    ("15HA", "PFUTP Regulations"), ("15G", "PIT Regulations"), ("15A(b)", "SAST Regulations"),
    ("15HB", "Stock Brokers Regulations"), ("15HB", "LODR Regulations"), ("15A(a)", "SEBI Act"),
    ("15EB", "Investment Advisers Regulations"), ("15HB", "Debenture Trustees Regulations"),
]
AMOUNTS = [100_000, 150_000, 200_000, 250_000, 300_000, 400_000, 500_000, 600_000, 750_000, 800_000,
           1_000_000, 1_200_000, 1_500_000, 2_500_000, 3_500_000, 5_000_000, 10_000_000, 14_000_000]

_ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen "
         "Seventeen Eighteen Nineteen").split()
_TENS = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def group_indian(n: int) -> str:
    """3500000 -> '35,00,000'."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, parts = s[:-3], [s[-3:]]
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(parts)


def in_words(n: int) -> str:
    """3550000 -> 'Thirty Five Lakh Fifty Thousand'."""
    def small(k: int) -> str:
        return _ONES[k] if k < 20 else _TENS[k // 10] + (f" {_ONES[k % 10]}" if k % 10 else "")

    out = []
    for size, word in ((10_000_000, "Crore"), (100_000, "Lakh"), (1_000, "Thousand")):
        if n >= size:
            out.append(f"{small(n // size)} {word}")
            n %= size
    if n:
        raise ValueError("amounts are whole thousands")
    return " ".join(out)


def money(rng: random.Random, n: int, words: bool = True) -> str:
    mark = rng.choice(["Rs. ", "Rs.", "₹", "₹ ", "` ", "`"])
    text = f"{mark}{group_indian(n)}/-"
    return f"{text} (Rupees {in_words(n)} {rng.choice(['only', 'Only'])})" if words else text


def make_name(rng: random.Random, split: str) -> str:
    if rng.random() < 0.4:
        return f"{rng.choice(FIRM[split])} {rng.choice(FIRM_KIND[split])}"
    middle = f"{rng.choice('ABDGHKMPRSV')} " if rng.random() < 0.3 else ""
    return f"{rng.choice(FIRST[split])} {middle}{rng.choice(LAST[split])}"


# ── wording, per split ────────────────────────────────────────────
PLEA = {
    "train": [
        "In its reply the Noticee stated that it is willing to settle the matter on payment of {amt}.",
        "The Noticee requested that a lenient view be taken and offered to pay {amt} towards settlement.",
        "It was contended that in a similar matter the Hon'ble SAT had reduced the penalty to {amt}.",
    ],
    "test": [
        "The authorised representative prayed that the penalty, if any, be restricted to {amt}.",
        "Reliance was placed on an earlier order in which another entity was directed to pay a penalty of {amt}.",
    ],
}
RANGE = {
    "train": "The said section provides for a penalty which shall not be less than {lo} but which may extend to {hi}.",
    "test": "A person in default is liable under the Act to a penalty of up to {hi}, subject to a minimum of {lo}.",
}
IMPOSE = {
    "train": [
        "in exercise of the powers conferred upon me under section 15-I of the SEBI Act read with rule 5 of the "
        "Rules, I hereby {hdr}impose a monetary penalty of {amt} on the Noticee, {name}, under section {sec} of the SEBI Act",
        "in exercise of power conferred u/s 15-I of the SEBI Act, I impose a penalty of {amt} on {name} {hdr}u/s "
        "{sec} of the SEBI Act, 1992",
    ],
    "test": [
        "I find it appropriate, in terms of section 15-I of the SEBI Act, that {name} be {hdr}visited with a penalty "
        "of {amt} under the provisions of section {sec} of the SEBI Act, 1992",
        "acting under section 15-I of the SEBI Act and rule 5 of the Rules, a penalty under section {sec} of the SEBI "
        "Act amounting to {amt} {hdr}is hereby levied upon {name}",
    ],
}
ALSO = {
    "train": "and a further penalty of {amt} under section {sec} of the SEBI Act for the violation of the {prov}",
    "test": "besides which {amt} is payable by the same Noticee under section {sec} for breach of the {prov}",
}
VIOLATED = {
    "train": ["The allegation that the Noticee violated the {provs} stands established.",
              "I therefore hold that the Noticee has violated the provisions of the {provs}."],
    "test": ["The material on record is sufficient to conclude that there was non-compliance with the {provs}."],
}
CLOSED = {
    "train": [
        "It is noted from the death certificate that the Noticee, {name}, has expired. The proceedings against the "
        "Noticee {hdr}abate and the SCN is disposed of without imposition of any monetary penalty.",
        "The allegation against {name} is not established. I hereby dispose of the adjudication proceedings "
        "{hdr}initiated against the Noticee vide SCN dated {date}.",
    ],
    "test": [
        "As {name} has been struck off from the register of companies, nothing survives for consideration and the "
        "{hdr}SCN dated {date} stands disposed of accordingly.",
        "The charge against {name} {hdr}fails. No penalty is being imposed and the matter is closed.",
    ],
}
TAIL = {
    "train": "The Noticee shall remit / pay the said amount of penalty within 45 days of receipt of this order through "
             "online payment facility available on the website of SEBI. In the event of failure to pay, recovery "
             "proceedings may be initiated under section 28A of the SEBI Act.",
    "test": "The amount shall be paid within forty five days of receipt of this order by using the payment link on the "
            "SEBI website, failing which action under section 28A of the SEBI Act may follow.",
}
MONTHS = "January February March April May June July August September October November December".split()


def _date(rng: random.Random) -> str:
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28):02d}, {rng.randint(2015, 2026)}"


def _table(rng: random.Random, split: str, rows: list[dict]) -> str:
    """A penalty table as text extraction returns it: one line, cells out of order."""
    if split == "train":
        head = "Noticee No. Name of Noticee Penalty under section Penalty amount"
        cells = [f"{i} {r['name']} Section {r['charging_section']} of the SEBI Act {money(rng, r['penalty_inr'])}"
                 for i, r in enumerate(rows, 1)]
    else:  # amount first: the scrambled layout in guideline 3.2
        head = "Penalty amount Sr. no. Name of the Noticee Charging provision"
        cells = [f"{money(rng, r['penalty_inr'])} {i} {r['name']} {r['charging_section']} of SEBI Act, 1992"
                 for i, r in enumerate(rows, 1)]
    return f"{head} {' '.join(cells)}"


def make_order(rng: random.Random, split: str) -> dict:
    """One record in the format `preprocess.py` reads."""
    kind = rng.choices(["single", "double", "table", "closed"], weights=[45, 12, 25, 18])[0]
    names: list[str] = []
    while len(names) < (rng.randint(2, 4) if kind == "table" else 1):
        if (n := make_name(rng, split)) not in names:
            names.append(n)
    violations = rng.sample(VIOLATIONS, 2 if kind == "double" else 1)
    if kind == "double" and violations[0][0] == violations[1][0]:
        violations[1] = next(v for v in VIOLATIONS if v[0] != violations[0][0])
    provisions = [] if kind == "closed" else [p for _, p in violations]

    header = (f"Adjudication Order in respect of {names[0]} in the matter of {rng.choice(FIRM[split])} "
              f"{rng.choice(['Industries', 'Exports', 'Infra'])} Limited Page {rng.randint(8, 20)} of {rng.randint(21, 30)} ")
    hdr = header if rng.random() < 0.5 else ""
    para = rng.randint(20, 60)
    parts = []
    if rng.random() < 0.6:
        parts.append(rng.choice(PLEA[split]).format(amt=money(rng, rng.choice(AMOUNTS), rng.random() < 0.5)))
    if rng.random() < 0.5:
        parts.append(RANGE[split].format(lo=money(rng, 100_000), hi=money(rng, 10_000_000)))

    if kind == "closed":
        rows = [{"name": names[0], "penalty_inr": None, "charging_section": None}]
        parts.append(rng.choice(CLOSED[split]).format(name=names[0], hdr=hdr, date=_date(rng)))
    else:
        parts.append(rng.choice(VIOLATED[split]).format(provs=" and the ".join(provisions)))
        if kind == "table":
            rows = [{"name": n, "penalty_inr": rng.choice(AMOUNTS), "charging_section": violations[0][0]} for n in names]
            parts.append("Having considered all the facts and circumstances of the case, the following penalty is "
                         f"imposed on the Noticees: {hdr}{_table(rng, split, rows)}")
        else:
            rows = [{"name": names[0], "penalty_inr": rng.choice(AMOUNTS), "charging_section": s} for s, _ in violations]
            sentence = rng.choice(IMPOSE[split]).format(
                hdr=hdr, amt=money(rng, rows[0]["penalty_inr"]), name=names[0], sec=rows[0]["charging_section"])
            if kind == "double":
                sentence += " " + ALSO[split].format(
                    amt=money(rng, rows[1]["penalty_inr"]), sec=rows[1]["charging_section"], prov=violations[1][1])
            parts.append(f"Having regard to the factors in section 15J, {sentence}.")
        parts.append(TAIL[split])
    parts.append(f"In terms of rule 6 of the Rules, a copy of this order is sent to the Noticee and to SEBI. "
                 f"Place: Mumbai Date: {_date(rng)} ADJUDICATING OFFICER")

    text = " ".join(f"{para + i}. {p}" for i, p in enumerate(parts))
    gold = {
        "noticees": rows,
        "violated_provisions": provisions,
        "penalty_type": "none" if kind == "closed" else "monetary",
        "total_penalty_inr": sum(r["penalty_inr"] or 0 for r in rows),
    }
    return {"text": text, "gold": gold, "label_source": SOURCE, "kind": kind}


def make_split(split: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(f"{seed}-{split}")
    return [{"id": f"synthetic-{split}-{i:05d}", **make_order(rng, split)} for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--test", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", args.train), ("test", args.test)):
        path = args.out / f"{split}.jsonl"
        rows = make_split(split, n, args.seed)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{split}: {len(rows)} synthetic orders -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
