"""Seed corpus.db so fetch_orders.py --fetch-set crawls exactly the committed split ids.

    python seed_corpus_db.py <bench-checkout> <sebi_orders.db>

Dates and titles come from release/listing.csv. 20 pilot orders are not in that
file, so theirs come from the Sebi-Explorer DB. It stops if any id has neither,
because an order's date decides its split.
"""
import csv
import json
import sqlite3
import sys
from pathlib import Path

bench, explorer = Path(sys.argv[1]), sys.argv[2]
ids = [u for s in ("train", "test")
       for u in json.loads((bench / f"data/splits/{s}_ids.json").read_text(encoding="utf-8"))]
with (bench / "release/listing.csv").open(encoding="utf-8", newline="") as f:
    meta = {r["url"]: (r["order_date"], r["title"], r["doc_type"]) for r in csv.DictReader(f)}
old = sqlite3.connect(explorer)
for url, date, title in old.execute("SELECT url, order_date, title FROM orders"):
    meta.setdefault(url, (date, title, "adjudication"))
old.close()
missing = [u for u in ids if u not in meta or not meta[u][0]]
if missing:
    raise SystemExit(f"{len(missing)} ids have no date, e.g. {missing[0]}")

db = bench / "data/corpus.db"
db.parent.mkdir(exist_ok=True)
conn = sqlite3.connect(db)
conn.executescript("""
    CREATE TABLE IF NOT EXISTS listing (url TEXT PRIMARY KEY, order_date TEXT, year INTEGER,
        title TEXT, doc_type TEXT, page INTEGER, scraped_at TEXT);
    CREATE TABLE IF NOT EXISTS fetch_set (url TEXT PRIMARY KEY);
""")
conn.executemany("INSERT OR IGNORE INTO listing VALUES (?,?,?,?,?,NULL,NULL)",
                 [(u, meta[u][0], int(meta[u][0][:4]), meta[u][1], meta[u][2]) for u in ids])
conn.executemany("INSERT OR IGNORE INTO fetch_set VALUES (?)", [(u,) for u in ids])
conn.commit()
print("fetch_set", conn.execute("SELECT COUNT(*) FROM fetch_set").fetchone()[0])
conn.close()
