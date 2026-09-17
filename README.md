# indic-reg-model

A QLoRA fine-tune of Qwen2.5-1.5B-Instruct for [indic-reg-bench](https://github.com/siddharthgaur1/indic-reg-bench) (SEBI enforcement orders, tasks T1–T5).

## Status

**No model, no results.** indic-reg-bench has 0 gold labels, and this repo does not train or score on silver ones. What works today:

| Component | State |
|---|---|
| `data/download.py` — collect eval sets from a benchmark checkout | ✅ tested |
| `data/preprocess.py` — records → instruction pairs, gold-only by default | ✅ tested |
| Training, eval, serving, OpenEval adapter, Docker | ❌ blocked on gold labels |

## Data

Order text is not redistributed. Build it in an indic-reg-bench checkout first (see `python data/download.py --help`), then:

```bash
pip install -r requirements-dev.txt
python data/download.py --bench ../indic-reg-bench
python data/preprocess.py
python -m pytest tests -q
```
