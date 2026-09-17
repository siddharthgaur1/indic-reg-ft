import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from preprocess import ABSTAIN, build, clean_text, excerpt, to_pair  # noqa: E402

ORDER = ("BEFORE THE ADJUDICATING OFFICER\fSECURITIES AND EXCHANGE BOARD OF INDIA\r\n"
         "In respect of: Shah Investor’s Home Limited\n\n\n\n"
         "The Noticee submitted a willingness to settle for Rs. 1,00,000/-.\n"
         "I hereby impose a penalty of Rs. 40,00,000/- (Rupees Forty Lakh Only) under Section 15HB.")
T1_GOLD = {"noticees": [{"name": "Shah Investor’s Home Limited", "penalty_inr": 4000000,
                         "charging_section": "15HB"}],
           "violated_provisions": [], "penalty_type": "monetary", "total_penalty_inr": 4000000}


# ── clean_text ──────────────────────────────────────────────────────

def test_clean_text_normalises_pdf_artifacts():
    out = clean_text("proﬁt  \t of­ Rs. 5​ lakh\r\n\f\n\n\nnext")
    assert out == "profit of Rs. 5 lakh\n\nnext"


def test_clean_text_keeps_what_labels_match_against():
    s = "Investor’s Home ₹ 1,00,000/- Section 15-I, FY 2024-25"
    assert clean_text(s) == s


def test_clean_text_whitespace_only_is_empty():
    assert clean_text(" \f\r\n​ ") == ""


# ── excerpt ─────────────────────────────────────────────────────────

def test_excerpt_short_text_untouched():
    assert excerpt("short", 100) == ("short", False)


def test_excerpt_head_and_tail_within_budget():
    text = "HEAD" + "x" * 10_000 + "PENALTY IMPOSED"
    out, truncated = excerpt(text, 300)
    assert truncated and len(out) == 300
    assert out.startswith("HEAD") and out.endswith("PENALTY IMPOSED")


@pytest.mark.parametrize("pos", [0, 5_000, 9_990])
def test_excerpt_span_always_in_window(pos):
    text = "x" * 10_000
    text = text[:pos] + "Rs. 1,00,000/-" + text[pos:]
    out, truncated = excerpt(text, 200, span="Rs. 1,00,000/-")
    assert truncated and len(out) == 200 and "Rs. 1,00,000/-" in out


def test_excerpt_missing_span_raises():
    with pytest.raises(ValueError, match="span not found"):
        excerpt("y" * 500, 100, span="Rs. 9/-")


# ── to_pair ─────────────────────────────────────────────────────────

def test_t1_output_is_json_with_rupee_ints_and_unicode_names():
    pair = to_pair("t1_extraction", {"id": "o1", "text": ORDER, "gold": T1_GOLD}, 10_000)
    assert json.loads(pair["output"]) == T1_GOLD
    assert "’" in pair["output"]  # not escaped to \\u2019
    assert pair["label_source"] == "human" and pair["truncated"] is False
    assert "\f" not in pair["input"] and " " not in pair["input"]


def test_t3_integer_gold_and_question_in_input():
    pair = to_pair("t3_numeric", {"id": "o1", "text": ORDER, "question": "Total penalty?", "gold": 4000000}, 10_000)
    assert pair["output"] == "4000000"
    assert pair["input"].startswith("Question: Total penalty?\n\n")


def test_t4_abstain_gold_passes_through():
    pair = to_pair("t4_abstention", {"id": "o1", "text": ORDER, "question": "Disgorgement?", "gold": ABSTAIN}, 10_000)
    assert pair["output"] == ABSTAIN and ABSTAIN in pair["instruction"]


def test_t5_span_found_after_cleaning_both_sides():
    rec = {"id": "o1", "text": ORDER, "span": "Rs. 1,00,000/-", "gold": "proposed_by_noticee"}
    pair = to_pair("t5_attribution", rec, 60)
    assert pair["truncated"] and "Rs. 1,00,000/-" in pair["input"].split("\n\n", 1)[1]


@pytest.mark.parametrize("task,rec,msg", [
    ("t1_extraction", {"id": "o1", "text": ORDER}, "missing gold"),
    ("t1_extraction", {"id": "o1", "text": "\f ​", "gold": T1_GOLD}, "empty text"),
    ("t1_extraction", {"text": ORDER, "gold": T1_GOLD}, "missing id"),
    ("t3_numeric", {"id": "o1", "text": ORDER, "gold": 5}, "missing question"),
    ("t3_numeric", {"id": "o1", "text": ORDER, "question": "q", "gold": True}, "boolean gold"),
    ("t5_attribution", {"id": "o1", "text": ORDER, "span": "Rs. 1,00,000/-", "gold": "settled"}, "unknown attribution"),
    ("t5_attribution", {"id": "o1", "text": ORDER, "gold": "imposed"}, "missing span"),
    ("t9_made_up", {"id": "o1", "text": ORDER, "gold": 1}, "unknown task"),
])
def test_bad_records_rejected(task, rec, msg):
    with pytest.raises(ValueError, match=msg):
        to_pair(task, rec, 10_000)


def test_zero_penalty_gold_is_not_treated_as_missing():
    pair = to_pair("t3_numeric", {"id": "o1", "text": ORDER, "question": "q", "gold": 0}, 10_000)
    assert pair["output"] == "0"


# ── build ───────────────────────────────────────────────────────────

def _write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")


def test_build_gold_only_by_default_and_counts_skips(tmp_path):
    gold = {"id": "o1", "text": ORDER, "gold": T1_GOLD, "label_source": "human"}
    silver = {"id": "o2", "text": ORDER, "gold": T1_GOLD, "label_source": "model:ollama-llama3.2"}
    _write(tmp_path / "test" / "t1_extraction.jsonl", [gold, silver, gold, "{not json", ""])

    splits, skipped = build(tmp_path, 10_000)
    assert [p["id"] for p in splits["test"]] == ["o1"]
    assert sum(skipped.values()) == 3
    assert any("silver" in r for r in skipped) and any("duplicate" in r for r in skipped)

    splits, _ = build(tmp_path, 10_000, allow_silver=True)
    assert {p["label_source"] for p in splits["test"]} == {"human", "model:ollama-llama3.2"}


def test_build_keeps_several_questions_per_order(tmp_path):
    rows = [{"id": "o1", "text": ORDER, "question": q, "gold": ABSTAIN} for q in ("a?", "b?")]
    _write(tmp_path / "test" / "t4_abstention.jsonl", rows)
    splits, skipped = build(tmp_path, 10_000)
    assert len(splits["test"]) == 2 and not skipped


def test_build_refuses_train_test_leakage(tmp_path):
    rec = {"id": "o1", "text": ORDER, "gold": "15HB"}
    _write(tmp_path / "train" / "t2_charging_section.jsonl", [rec])
    _write(tmp_path / "test" / "t2_charging_section.jsonl", [rec])
    with pytest.raises(ValueError, match="both train and test"):
        build(tmp_path, 10_000)


def test_build_matches_benchmark_fixture_schema():
    """The benchmark's own smoke fixtures must preprocess cleanly - catches schema drift."""
    import indic_reg_bench
    fixtures = Path(indic_reg_bench.__file__).resolve().parents[2] / "tests" / "fixtures" / "smoke"
    if not fixtures.is_dir():
        pytest.skip("benchmark installed without its tests (non-editable install)")
    for path in fixtures.glob("t*_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                to_pair(path.stem, json.loads(line), 3000)
