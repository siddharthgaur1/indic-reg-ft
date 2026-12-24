# indic-reg-model

Can a small model be fine-tuned to read SEBI enforcement orders? This repo trains and evaluates one for task T1 (who was penalised, how much, under which section) of [indic-reg-bench](https://github.com/siddharthgaur1/indic-reg-bench).

**Answer so far: training on synthetic orders teaches the synthetic orders.** A 0.5B model fine-tuned on 600 generated orders goes from 0.13 to 0.59 on held-out generated orders. On real orders it reads the penalty slightly *less* reliably than the model it started from.

## Results

indic-reg-bench has no human labels yet, so **there is no benchmark score here**. There are two weaker checks. Brackets are 95% bootstrap intervals over orders.

| System (Qwen2.5-0.5B-Instruct, CPU) | Synthetic, held out (n=120): full row F1 | Real orders (n=69): total penalty right |
|---|---|---|
| Untuned | 0.13 (0.08–0.19) | **0.96 (0.90–1.00)** |
| Untuned, two worked examples in the prompt | 0.36 (0.30–0.42) | 0.29 (0.19–0.39) |
| Fine-tuned (LoRA, 600 synthetic orders) | **0.59 (0.50–0.67)** | 0.86 (0.77–0.93) |
| Regex floor | 0.03 (0.00–0.06) | 0.88 (0.80–0.96) |
| Always answer ₹5,00,000 | – | 0.46 (0.35–0.58) |

All metrics: [synthetic](eval/results/synthetic/RESULTS.md), [real](eval/results/regex-located/RESULTS.md).

- **The gain does not transfer.** On real orders the fine-tuned model is 0.10 below the untuned one (paired interval −0.19 to −0.01). Some of its failures are new: it echoes the page header, or repeats one regulation until it runs out of tokens.
- **The two columns are not comparable.** The real orders are the easy ones: a strict pattern had to find exactly one penalty in them, stated in digits and in matching words. That also favours the regex row. Only the amount is checked, not the name or section.
- **What it learned:** the output format (119 of 120 synthetic answers in the asked-for shape, against 0 of 120 untuned) and telling the charging section from the sections that merely confer the power to penalise.
- **What it did not learn:** penalty tables whose columns PDF extraction has scrambled into an unseen order (0.13, no better than untuned; two worked examples reach 0.39).
- **Few-shot results depend on the examples.** They are the first two training orders, chosen before seeing any result and not tuned.
- The answer reader was made more lenient after the first scoring, because the untuned model's bare lists were being counted as wrong. On the synthetic orders that changed only the untuned rows.
- One test phrase, "Reliance was placed on an earlier order", makes the untuned model list a noticee called Reliance (31 of 120 answers, against 6 fine-tuned). Dropping those rows changes the fine-tuning gain from +0.45 to +0.44.
- Seconds per order are in the result files. They are approximate, since other jobs shared the machine.

One training seed, one model size. No frontier API was compared: that needs a key.

## What would make this a real result

Human labels. `train/train.py` accepts them today (`label_source: "human"`) and refuses labels written by a model, or a mixture of sources.

## Reproduce

```bash
pip install -r requirements-dev.txt -r requirements-train.txt
python data/synthetic.py                     # 600 train + 120 test, seed 42
python train/train.py --config config.cpu.yaml --data data/synthetic/train.jsonl --out adapters/synthetic-0.5b   # about 26 min on 4 vCPUs
python eval/bench.py --system adapters/synthetic-0.5b --config config.cpu.yaml --data data/synthetic/test.jsonl
python eval/bench.py --system base --shots 2 --config config.cpu.yaml --data data/synthetic/test.jsonl
python -m pytest tests -q
```

The trained adapter is in `adapters/synthetic-0.5b`. For the real orders, fetch them in an indic-reg-bench checkout (`python scripts/fetch_orders.py --queue`), then run `python data/real_check.py --bench ../indic-reg-bench` and pass `data/real_check/orders.jsonl` as `--data`. Order text is SEBI's and is not redistributed, and neither are model answers about the real people in it.

## How the synthetic orders work

`data/synthetic.py` picks the answer first and writes the end of an order around it, so the label is known and no model is involved. The text carries traps seen in real orders: an amount the noticee pleaded for, the statutory maximum, a page header in mid-sentence, a backtick where the rupee sign was, two penalties on one noticee, flattened tables. Test orders use wording, table layouts and names that never occur in training.

## Status

| Component | State |
|---|---|
| `data/`: benchmark download, preprocessing, synthetic generator, real-order check | ✅ tested |
| `train/train.py` | ✅ tested, run on CPU |
| `eval/`: saved predictions, then scoring | ✅ tested |
| `config.yaml`: QLoRA on the 1.5B model | not run, needs a GPU |
| `serve/`, Dockerfile | not written: no model here is worth serving yet |
