import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "data"), str(ROOT / "train"), str(ROOT / "eval")]
import bench  # noqa: E402
import render_results  # noqa: E402
import synthetic  # noqa: E402
import train as trainer  # noqa: E402


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def records():
    return synthetic.make_split("test", 12, 7)


def predictions(records, name, wrong=False):
    return [{"id": r["id"], "system": name, "prediction": None if wrong else r["gold"],
             "error": "ValueError: x" if wrong else None, "latency_s": 0.5, "raw": "no idea" if wrong else json.dumps(r["gold"])} for r in records]


def test_training_refuses_model_labels_and_mixtures(tmp_path, records):
    silver = [{**r, "label_source": "model:llama3.2"} for r in records]
    for rows in (silver, records + [{**records[0], "label_source": "human"}]):
        with pytest.raises(ValueError, match="train on one of"):
            trainer.load_pairs(write(tmp_path / "d", rows), 3000)
    pairs, source = trainer.load_pairs(write(tmp_path / "d", records), 3000)
    assert source == "synthetic" and len(pairs) == 12


def test_perfect_and_failed_systems_render(tmp_path, records):
    good = write(tmp_path / "good", predictions(records, "good"))
    bad = write(tmp_path / "bad", predictions(records, "bad", wrong=True))
    out = render_results.render(records, [bad, good], resamples=200)
    assert "Synthetic orders, not a benchmark result" in out
    assert "| full_triple_f1 | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) |" in out
    assert "| full_triple_f1 | +1.00 (+1.00 to +1.00) * |" in out
    assert "| answers that are not JSON | 12 | 0 |" in out


def test_results_must_cover_the_same_orders(tmp_path, records):
    with pytest.raises(ValueError, match="does not cover"):
        render_results.render(records, [write(tmp_path / "p", predictions(records[1:], "x"))])


def test_an_answer_that_is_not_json_is_an_error(records):
    class Fixed:
        def answer(self, batch):
            return ["no idea"] * len(batch)

    rows = bench.run(Fixed(), "fixed", records, batch_size=5)
    assert [r["id"] for r in rows] == [r["id"] for r in records]
    assert all(r["prediction"] is None and "no JSON" in r["error"] for r in rows)


def test_train_then_evaluate_a_tiny_model(tmp_path, records):
    """The whole path on a random two-layer model: loss falls, and the adapter loads."""
    pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {t: i for i, t in enumerate(["<|im_start|>", "<|im_end|>", *alphabet])}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|im_end|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    torch.manual_seed(0)
    base = tmp_path / "base"
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=2,
                                 max_position_embeddings=4096)).save_pretrained(base)
    fast.save_pretrained(base)
    cfg = {"base_model": "tiny", "seed": 1,
           "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"], "load_in_4bit": False},
           "training": {"learning_rate": 1e-2, "num_train_epochs": 5, "per_device_train_batch_size": 2,
                        "gradient_accumulation_steps": 2, "warmup_ratio": 0.0, "max_seq_length": 4096},
           "data": {"max_chars": 3000}}
    pairs, source = trainer.load_pairs(write(tmp_path / "d", records[:8]), 3000)
    run = trainer.train(cfg, pairs, source, tmp_path / "adapter", str(base))
    assert run["steps"] == 10 and run["dropped_too_long"] == 0 and run["label_source"] == "synthetic"

    saved = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert saved["base_model_name_or_path"] == "tiny"  # not the local path

    # The same prompts and answers, scored before and after: training must have helped.
    from peft import PeftModel
    enc = [trainer.encode(fast, p, 4096) for p in pairs[:2]]
    batch = trainer.collate(enc, fast.pad_token_id)
    plain = Qwen2ForCausalLM.from_pretrained(base)
    with torch.inference_mode():
        before = plain(**batch).loss.item()
        # Computing only the last logits must not change the loss.
        width = batch["input_ids"].shape[1]
        full = torch.nn.functional.pad(batch["labels"], (width - batch["labels"].shape[1], 0), value=trainer.IGNORE)
        whole = plain(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=full).loss.item()
        after = PeftModel.from_pretrained(plain, tmp_path / "adapter")(**batch).loss.item()
    assert whole == pytest.approx(before, rel=1e-4)
    assert after < before

    system = bench.LocalModel(cfg, str(base), tmp_path / "adapter", [])
    assert len(bench.run(system, "tiny", records[:2], batch_size=2)) == 2


def test_command_line_reports_missing_data(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "train/train.py"), "--data", str(tmp_path / "no"), "--out",
                        str(tmp_path / "o")], capture_output=True, text=True)
    assert p.returncode == 1 and "run data/synthetic.py" in p.stderr


def test_real_check_reports_the_constant_answer_floor(tmp_path):
    recs = [{"id": str(i), "gold": {"total_penalty_inr": 500000 if i < 6 else 100}, "label_source": "regex-located"}
            for i in range(10)]
    rows = [{"id": str(i), "system": "s", "prediction": {"total_penalty_inr": 100}, "error": None, "latency_s": 1.0,
             "raw": '{"noticees": [], "total_penalty_inr": 100}'}
            for i in range(10)]
    out = render_results.render(recs, [write(tmp_path / "p", rows)], resamples=200)
    assert "| s | 0.40" in out and "| *always answer 500000* | 0.60" in out and "Not a benchmark result" in out
