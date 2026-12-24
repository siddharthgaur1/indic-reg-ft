---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
license: apache-2.0
---

# synthetic-0.5b

LoRA adapter (r=16 on `q_proj` and `v_proj`) for Qwen2.5-0.5B-Instruct, trained on 600 **synthetic** SEBI-style orders from `data/synthetic.py`. `run.json` holds the configuration and loss.

It has never been scored on human labels. Results and known failures are in the repository README. Do not use it to read real orders for any purpose that matters.
