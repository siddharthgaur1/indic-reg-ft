"""
Collect labelled eval sets from a local indic-reg-bench checkout.

    python data/download.py --bench ../indic-reg-bench

Nothing is downloaded from HuggingFace: the HF release has no order text and no
labels, by design. Text and labels only exist in a benchmark checkout after:

    python scripts/fetch_orders.py --fetch-set          # hours; text from sebi.gov.in
    python scripts/label.py --task t1 --split train      # and --split test; t1/t4/t5 only
    python scripts/build_eval_set.py --labels labels/t1.jsonl

which writes data/splits/<split>/<task>.jsonl. This copies those into data/raw/.
Fine-tuning needs train-split gold; label.py defaults to --split test.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("t1_extraction", "t2_charging_section", "t3_numeric", "t4_abstention", "t5_attribution")


def collect(bench: Path, out: Path) -> dict[str, dict[str, int]]:
    """Copy <bench>/data/splits/<split>/<task>.jsonl to <out>/<split>/. Returns {file: {label_source: n}}."""
    splits = bench / "data" / "splits"
    if not splits.is_dir():
        raise FileNotFoundError(f"{splits} not found - is {bench} an indic-reg-bench checkout?")
    counts: dict[str, dict[str, int]] = {}
    for src in sorted(splits.glob("*/*.jsonl")):
        if src.stem not in TASKS:
            continue
        dest = out / src.parent.name / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        by_source: dict[str, int] = {}
        for line in dest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                s = json.loads(line).get("label_source", "human")
                by_source[s] = by_source.get(s, 0) + 1
        counts[f"{src.parent.name}/{src.name}"] = by_source
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, default=ROOT.parent / "indic-reg-bench")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    args = ap.parse_args()
    try:
        counts = collect(args.bench, args.out)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    if not counts:
        print(f"no eval sets under {args.bench}/data/splits - build them first (see --help)", file=sys.stderr)
        return 1
    for name, by_source in counts.items():
        print(f"{name}: " + ", ".join(f"{n} {s}" for s, n in sorted(by_source.items())))
    if not any("human" in c for c in counts.values()):
        print("!! no gold (human) labels yet - preprocess.py will produce nothing without --allow-silver",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
