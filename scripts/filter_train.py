"""Remove from train every order that leaks into the test split.

A temporal split alone is not enough here: matters and parties span the 2023 cut,
and SEBI issues near-identical orders across a matter. The test split stays frozen,
so only train loses orders. A train order is removed if any of these hold:

- matter: same matter as a test order
- entity: same named party in the titles of a train and a test order
- body: a named party from one side's title appears in the other side's text
- near_duplicate: only with --threshold; estimated word 5-shingle Jaccard with a
  test order at or above it, after removing boilerplate
- not_labellable: not fetched, a corrigendum, or a scan with no text layer

Boilerplate is measured, not listed: a shingle in more than 5% of all orders is
dropped before comparing. Page headers cut through SEBI's text, so hand-picked
sections would miss much of it. The illiquid options family alone is over 5% of
orders, so its shared wording goes too; the matter rule already removes it.

Without --threshold this only reports the similarity distribution and writes no
split. Pick the threshold from that distribution, then run with it.

Writes ids and keys only, never order text.

    python scripts/filter_train.py --bench ../indic-reg-bench
    python scripts/filter_train.py --bench ../indic-reg-bench --threshold 0.5
"""

from __future__ import annotations

import argparse
from array import array
import heapq
import json
import re
import sqlite3
import sys
import zlib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SKETCH_SIZE = 256
BOILERPLATE_SHARE = 0.05
# Fixed-size counters rather than a dict of millions of shingles. A collision can
# only drop a rare shingle, and at 2,000 orders that barely moves the estimate.
BUCKETS = 2 ** 24
# One-word names ("titan") match ordinary words and other companies in order text.
MIN_ENTITY_WORDS = 2


def fold(text: str) -> str:
    """Lowercase words separated by single spaces, padded for whole-word search."""
    return f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "


def shingles(text: str) -> set[int]:
    words = fold(text).split()
    return {zlib.crc32(" ".join(words[i:i + 5]).encode()) for i in range(len(words) - 4)}


def boilerplate_filter(texts: list[str], share: float = BOILERPLATE_SHARE) -> tuple[array, int]:
    """Counters of how many documents hold each shingle, and the cut-off count."""
    counts = array("H", bytes(2 * BUCKETS))
    for text in texts:
        for h in shingles(text):
            counts[h % BUCKETS] += 1
    return counts, max(1, int(len(texts) * share))


def sketch(text: str, common: tuple[array, int] | None = None, k: int = SKETCH_SIZE) -> tuple[int, ...]:
    """The k smallest hashes of a document's word 5-shingles, boilerplate removed."""
    found = shingles(text)
    if common:
        counts, limit = common
        found = {h for h in found if counts[h % BUCKETS] <= limit}
    return tuple(heapq.nsmallest(k, found))


def jaccard(a: tuple[int, ...], b: tuple[int, ...], k: int = SKETCH_SIZE) -> float:
    """Bottom-k estimate: the share of the union's k smallest hashes found in both."""
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    union = heapq.nsmallest(k, sa | sb)
    return sum(h in sa and h in sb for h in union) / len(union)


def usable_entity(entity: str | None) -> bool:
    return bool(entity) and len(entity.split()) >= MIN_ENTITY_WORDS


def find_leaks(train: list[dict], test: list[dict], threshold: float | None = None,
               common: tuple[array, int] | None = None) -> tuple[dict[str, list[str]], list[dict]]:
    """Reasons each train order leaks, and each train order's closest test order.

    Each order is {id, matter, entity, text}. `matter` and `entity` may be None.
    """
    test_matters = {d["matter"] for d in test if d["matter"]}
    test_entities = {d["entity"] for d in test if d["entity"]}
    test_folded = [fold(d["text"]) for d in test]
    test_sketches = [sketch(d["text"], common) for d in test]
    searchable = [f" {e} " for e in test_entities if usable_entity(e)]

    leaks: dict[str, list[str]] = {}
    closest: list[dict] = []
    for d in train:
        reasons = []
        if d["matter"] in test_matters:
            reasons.append("matter")
        if d["entity"] in test_entities:
            reasons.append("entity")
        body = fold(d["text"])
        if any(e in body for e in searchable) or (
                usable_entity(d["entity"]) and any(f" {d['entity']} " in t for t in test_folded)):
            reasons.append("body")
        own = sketch(d["text"], common)
        scores = [jaccard(own, s) for s in test_sketches]
        best = max(scores, default=0.0)
        closest.append({"id": d["id"], "similarity": round(best, 3), "other_rules": list(reasons),
                        "test_id": test[scores.index(best)]["id"] if scores else None})
        if threshold is not None and best >= threshold:
            reasons.append("near_duplicate")
        if reasons:
            leaks[d["id"]] = reasons
    return leaks, closest


def distribution(closest: list[dict]) -> dict:
    """Train orders per 0.05 similarity bin: all of them, and those no other rule removes."""
    def bins(rows: list[dict]) -> dict[str, int]:
        return dict(sorted(Counter(f"{int(r['similarity'] * 20) / 20:.2f}" for r in rows).items()))
    rest = [r for r in closest if not r["other_rules"]]
    top = sorted(rest, key=lambda r: -r["similarity"])[:25]
    return {"all_train": bins(closest), "not_removed_by_other_rules": bins(rest),
            "closest_pairs_not_removed_by_other_rules": top}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True, help="indic-reg-bench checkout")
    ap.add_argument("--db", type=Path, default=None, help="default: <bench>/data/corpus.db")
    ap.add_argument("--threshold", type=float, default=None,
                    help="apply the near-duplicate rule and write the split; "
                         "without it, only report the distribution")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    args = ap.parse_args()

    sys.path.insert(0, str(args.bench / "scripts"))
    from build_test_queue import order_matter
    from task_viability import WASTE, classify, parse_title

    splits = args.bench / "data" / "splits"
    conn = sqlite3.connect(args.db or args.bench / "data" / "corpus.db")
    rows = {r[0]: r[1:] for r in conn.execute("SELECT url, title, text FROM order_text")}
    conn.close()

    def load(name: str) -> tuple[list[dict], list[str]]:
        ids = json.loads((splits / f"{name}_ids.json").read_text(encoding="utf-8"))
        docs, dropped = [], []
        for url in ids:
            title, text = rows.get(url, ("", None))
            if text is None or classify(title, len(text), text) in WASTE:
                dropped.append(url)
                continue
            matter = order_matter(url, {url: title})
            docs.append({"id": url, "matter": None if matter == url else matter,
                         "entity": parse_title(title)[0], "text": text})
        return docs, dropped

    train, train_dropped = load("train")
    test, test_dropped = load("test")
    texts = [d["text"] for d in train + test]
    leaks, closest = find_leaks(train, test, args.threshold, boilerplate_filter(texts))
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "similarity_distribution.json").write_text(json.dumps(
        {"boilerplate_share": BOILERPLATE_SHARE, "train_checked": len(train), "test_checked": len(test),
         "stripped": distribution(closest),
         "unstripped": distribution(find_leaks(train, test)[1])}, indent=1), encoding="utf-8")
    if args.threshold is None:
        print(f"distribution written to {args.results}; no threshold given, no split written")
        return 0

    def keys(docs: list[dict]) -> list[dict]:
        return [{k: d[k] for k in ("id", "matter", "entity")} for d in docs]

    kept = [d for d in train if d["id"] not in leaks]
    out = REPO / "data" / "splits"
    out.mkdir(parents=True, exist_ok=True)
    (out / "filtered_split.json").write_text(
        json.dumps({"train": keys(kept), "test": keys(test)}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    report = {
        "near_duplicate_threshold": args.threshold,
        "train_listed": len(train) + len(train_dropped),
        "train_not_labellable": len(train_dropped),
        "train_checked": len(train),
        "train_removed": len(leaks),
        "train_kept": len(kept),
        "test_listed": len(test) + len(test_dropped),
        "test_not_labellable": len(test_dropped),
        "removed_by_reason": dict(Counter(r for v in leaks.values() for r in v)),
        "removed_for_this_reason_only": dict(Counter(v[0] for v in leaks.values() if len(v) == 1)),
    }
    (args.results / "leakage_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
