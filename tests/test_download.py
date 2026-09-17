import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from download import collect  # noqa: E402


def test_collect_copies_task_files_and_counts_label_sources(tmp_path):
    splits = tmp_path / "bench" / "data" / "splits"
    (splits / "test").mkdir(parents=True)
    rows = [{"id": "a", "label_source": "human"}, {"id": "b", "label_source": "model:x"}, {"id": "c"}]
    (splits / "test" / "t1_extraction.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n\n", encoding="utf-8")
    (splits / "test" / "notes.jsonl").write_text("{}\n", encoding="utf-8")
    (splits / "test_ids.json").write_text("[]", encoding="utf-8")

    counts = collect(tmp_path / "bench", tmp_path / "raw")
    assert counts == {"test/t1_extraction.jsonl": {"human": 2, "model:x": 1}}
    assert (tmp_path / "raw" / "test" / "t1_extraction.jsonl").exists()
    assert not (tmp_path / "raw" / "test" / "notes.jsonl").exists()


def test_collect_not_a_checkout(tmp_path):
    with pytest.raises(FileNotFoundError, match="indic-reg-bench checkout"):
        collect(tmp_path, tmp_path / "raw")
