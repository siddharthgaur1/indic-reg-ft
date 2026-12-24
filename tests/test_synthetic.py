import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "data")]
import synthetic  # noqa: E402
from indic_reg_bench.numerals import amounts_agree, words_to_number  # noqa: E402
from preprocess import to_pair  # noqa: E402
from prompting import in_asked_shape, messages, parse_extraction  # noqa: E402


@pytest.mark.parametrize("n,text", [(100_000, "1,00,000"), (3_500_000, "35,00,000"), (14_000_000, "1,40,00,000"),
                                    (50_000, "50,000"), (500, "500")])
def test_indian_grouping(n, text):
    assert synthetic.group_indian(n) == text


@pytest.mark.parametrize("n", synthetic.AMOUNTS)
def test_words_say_the_same_amount(n):
    assert words_to_number(synthetic.in_words(n)) == n


@pytest.mark.parametrize("split", ["train", "test"])
def test_every_answer_is_in_the_text(split):
    for rec in synthetic.make_split(split, 300, seed=1):
        text, gold = rec["text"], rec["gold"]
        assert rec["label_source"] == "synthetic"
        assert gold["total_penalty_inr"] == sum(r["penalty_inr"] or 0 for r in gold["noticees"])
        for row in gold["noticees"]:
            assert row["name"] in text
            if row["penalty_inr"] is None:
                assert rec["kind"] == "closed" and gold["penalty_type"] == "none"
            else:
                assert synthetic.group_indian(row["penalty_inr"]) in text and row["charging_section"] in text
        assert all(p in text for p in gold["violated_provisions"])
        for numeral, words in re.findall(r"((?:Rs\. ?|₹ ?|` ?)[\d,]+)/- \((Rupees [^)]+)\)", text):
            assert amounts_agree(numeral, words)


def test_splits_share_no_names_or_wording():
    for table in (synthetic.FIRST, synthetic.LAST, synthetic.FIRM, synthetic.FIRM_KIND, synthetic.PLEA,
                  synthetic.IMPOSE, synthetic.VIOLATED, synthetic.CLOSED):
        assert not set(table["train"]) & set(table["test"])
    for table in (synthetic.RANGE, synthetic.ALSO, synthetic.TAIL):
        assert table["train"] != table["test"]


def test_generation_is_repeatable_and_seeded():
    assert synthetic.make_split("train", 20, 42) == synthetic.make_split("train", 20, 42)
    assert synthetic.make_split("train", 20, 42) != synthetic.make_split("train", 20, 43)


def test_two_penalties_on_one_noticee_use_different_sections():
    doubles = [r for r in synthetic.make_split("train", 300, 1) if r["kind"] == "double"]
    assert doubles
    for r in doubles:
        a, b = r["gold"]["noticees"]
        assert a["name"] == b["name"] and a["charging_section"] != b["charging_section"]


def test_parser_reads_back_the_training_target():
    rec = synthetic.make_split("train", 1, 42)[0]
    pair = to_pair("t1_extraction", rec, 3000)
    assert parse_extraction(pair["output"]) == rec["gold"]
    assert parse_extraction(f"```json\n{pair['output']}\n```") == rec["gold"]


@pytest.mark.parametrize("raw", ["", "The penalty is 5 lakh.", '{"noticees": [', "}{", '{"a": }'])
def test_parser_rejects_what_is_not_json(raw):
    with pytest.raises(ValueError):
        parse_extraction(raw)


def test_parser_survives_wrong_types():
    out = parse_extraction(json.dumps({"noticees": ["x", {"name": None, "charging_section": 15}],
                                       "violated_provisions": 4, "penalty_type": 3}))
    assert out == {"noticees": [{"name": "", "penalty_inr": None, "charging_section": None}],
                   "violated_provisions": [], "penalty_type": None, "total_penalty_inr": 0}


def test_a_bare_list_is_read_but_not_counted_as_the_asked_shape():
    """What the untuned model really returns. Scoring it zero measured formatting, not reading."""
    raw = """```json
[{"name": "Rohan V Bansal", "penalty_inr": "7,50,000", "charging_section": "section 15HB of the SEBI Act, 1992",
  "violated_provisions": "PIT Regulations", "penalty_type": "monetary"}]
```"""
    out = parse_extraction(raw)
    assert out["noticees"][0]["penalty_inr"] == 750_000 and out["total_penalty_inr"] == 750_000
    assert out["violated_provisions"] == ["PIT Regulations"] and out["penalty_type"] == "monetary"
    assert parse_extraction(raw.replace("[", "", 1).replace("]", "", 1)) == out
    assert not in_asked_shape(raw)
    assert in_asked_shape('{"noticees": []}') and not in_asked_shape("nothing")


def test_text_after_a_complete_answer_is_ignored_but_not_counted_as_the_asked_shape():
    raw = '{"noticees": [{"name": "Asha", "penalty_inr": 5, "charging_section": "15HA"}]}, {"place": "Mumbai"}]'
    assert parse_extraction(raw)["noticees"][0]["name"] == "Asha"
    assert not in_asked_shape(raw)


def test_worked_examples_come_before_the_question_and_the_answer_is_withheld():
    a, b = (to_pair("t1_extraction", r, 3000) for r in synthetic.make_split("train", 2, 42))
    turns = messages(b, [a])
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert turns[1]["content"] == a["output"] and b["output"] not in turns[-1]["content"]
