"""The train filter, and the committed split it produced. No order text needed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("filter_train", REPO / "scripts" / "filter_train.py")
filter_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(filter_train)

FILLER = " ".join(f"word{i}" for i in range(400))
OTHER = " ".join(f"other{i}" for i in range(400))
SPLIT = REPO / "data" / "splits" / "filtered_split.json"


def doc(id_, text=OTHER, matter=None, entity=None):
    return {"id": id_, "matter": matter, "entity": entity, "text": text}


def reasons(train_doc, test_doc=None):
    test_doc = test_doc or doc("t", FILLER, "acme", "acme traders")
    return filter_train.find_leaks([train_doc], [test_doc])[0].get(train_doc["id"], [])


def test_unrelated_order_stays():
    assert reasons(doc("a", matter="beta", entity="beta holdings")) == []


def test_missing_keys_do_not_match_each_other():
    assert reasons(doc("a"), doc("t", FILLER)) == []


def test_shared_matter_is_removed():
    assert "matter" in reasons(doc("a", matter="acme"))


def test_shared_title_entity_is_removed():
    assert "entity" in reasons(doc("a", entity="acme traders"))


def test_test_party_named_in_train_body_is_removed():
    assert "body" in reasons(doc("a", f"{OTHER} M/s. Acme Traders was a counterparty"))


def test_train_party_named_in_test_body_is_removed():
    test = doc("t", f"{FILLER} Beta Holdings executed the trades")
    assert "body" in reasons(doc("a", entity="beta holdings"), test)


def test_body_match_needs_whole_words():
    assert reasons(doc("a", f"{OTHER} megaacme traderspace")) == []


def test_one_word_entity_is_not_searched_in_bodies():
    test = doc("t", FILLER, entity="titan")
    assert reasons(doc("a", f"{OTHER} titan"), test) == []


def test_near_duplicate_is_removed_and_distinct_text_is_not():
    almost = FILLER.replace("word200 ", "changed ")
    test = doc("t", FILLER)
    assert "near_duplicate" in filter_train.find_leaks([doc("a", almost)], [test], 0.5)[0]["a"]
    assert "b" not in filter_train.find_leaks([doc("b", OTHER)], [test], 0.5)[0]


def test_no_threshold_never_removes_for_similarity():
    assert filter_train.find_leaks([doc("a", FILLER)], [doc("t", FILLER)])[0] == {}


def test_shared_boilerplate_stops_counting_as_similarity():
    shared = " ".join(f"boiler{i}" for i in range(400))
    a, b = f"{shared} {FILLER}", f"{shared} {OTHER}"
    unstripped = filter_train.jaccard(filter_train.sketch(a), filter_train.sketch(b))
    others = [f"{shared} doc{i} " + " ".join(f"d{i}w{j}" for j in range(50)) for i in range(40)]
    common = filter_train.boilerplate_filter([a, b, *others])
    stripped = filter_train.jaccard(filter_train.sketch(a, common), filter_train.sketch(b, common))
    assert unstripped > 0.2
    assert stripped == 0.0


def test_text_unique_to_a_pair_survives_the_boilerplate_filter():
    others = [" ".join(f"d{i}w{j}" for j in range(50)) for i in range(40)]
    common = filter_train.boilerplate_filter([FILLER, FILLER, *others])
    assert filter_train.jaccard(filter_train.sketch(FILLER, common),
                                filter_train.sketch(FILLER, common)) == 1.0


def test_distribution_separates_what_other_rules_already_remove():
    closest = [{"id": "a", "similarity": 0.92, "other_rules": ["matter"], "test_id": "t"},
               {"id": "b", "similarity": 0.12, "other_rules": [], "test_id": "t"}]
    d = filter_train.distribution(closest)
    assert d["all_train"] == {"0.10": 1, "0.90": 1}
    assert d["not_removed_by_other_rules"] == {"0.10": 1}
    assert [r["id"] for r in d["closest_pairs_not_removed_by_other_rules"]] == ["b"]


def test_jaccard_estimate_is_close_on_half_overlap():
    words = [f"w{i}" for i in range(3000)]
    a = filter_train.sketch(" ".join(words[:2000]))
    b = filter_train.sketch(" ".join(words[1000:]))
    assert filter_train.jaccard(a, b) == pytest.approx(1 / 3, abs=0.1)


def test_empty_text_is_not_a_duplicate():
    assert filter_train.jaccard((), ()) == 0.0


@pytest.fixture
def split():
    if not SPLIT.exists():
        pytest.skip("filtered split not built yet")
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def values(rows, key):
    return {r[key] for r in rows if r[key]}


@pytest.mark.parametrize("key", ["id", "matter", "entity"])
def test_committed_split_has_zero_overlap(split, key):
    assert not values(split["train"], key) & values(split["test"], key)
    assert values(split["train"], key), "the check is measuring nothing"


def test_family_appears_only_in_test(split):
    family = "illiquid stock options bse"
    assert family in values(split["test"], "matter")
    assert family not in values(split["train"], "matter")
    assert not [r["id"] for r in split["train"] if "liquid" in r["id"]]
