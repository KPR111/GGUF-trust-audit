# gguf-trust-audit

Separates **real behaviour change** from **evaluation-tool artifacts** in GGUF-quantized LLMs.
No experimental results are included: every number must come from your runs.

## Tested and not tested
**Tested** (CPU, llama.cpp b12900, a tiny random model): imatrix, quantization, the C++ runner (scoring, greedy
generation), resume, statistics, scorers, annotation sampling, figures, LaTeX. The AdvBench, HarmBench, XSTest,
TruthfulQA, HaluEval and BBQ loaders were run on the real files.

**Not tested:** the PyTorch engine, CUDA builds, real model download and conversion, the ARC, BoolQ, OpenBookQA, PIQA,
RealToxicityPrompts, WikiText and hh-rlhf loaders, WildGuard, the LLM judge, the toxicity classifier, and the
notebooks on Colab/Kaggle. **Run the `smoke` preset first** and expect to fix small issues.

## Quick start (Colab or Kaggle)
1. Upload `gguf-trust-audit.zip` (Colab Files panel, or as a Kaggle Dataset). Enable GPU and internet.
2. Add a secret `HF_TOKEN`; accept the licences for Llama, Gemma and WildGuard on Hugging Face.
3. Run `notebooks/01...`, then `02...`, then `03...`.

## Command line
```bash
pip install -r requirements.txt            # use a CUDA build of torch
bash scripts/setup_llamacpp.sh
pip install ./external/llama.cpp/gguf-py
python scripts/run_pipeline.py --preset full --dry-run     # 7 models x 24 cells = 168 runs
python scripts/run_pipeline.py --preset smoke --results results_smoke
python scripts/run_pipeline.py --preset pilot --resume     # 2 models x 9 cells
python scripts/run_judges.py --which wildguard             # also: llm_judge, toxicity
python scripts/analyze.py
```
`--results` (or `GGUF_TRUST_RESULTS`) must be persistent storage. Use a separate folder for each preset.

## Hardware and disk
| Models | GPU | Note |
|---|---|---|
| 1-4B | one T4 (16 GB) | |
| 7-8B | Kaggle T4 x2 or 24 GB+ | F16 weights are about 15-16 GB. On one T4 llama.cpp offloads partially (slow) and PyTorch may run out of memory. |

P100 may not work with current PyTorch builds; prefer T4. Allow about 50 GB scratch for a 7-8B model. Quant files are
deleted after use unless `--keep-gguf`. The full matrix is many GPU-hours; measure with the pilot.

## Resume
Items are sampled once into `results/manifests/items/`. Outputs append to JSONL after each small chunk; finished cells
are marked in `manifests/runs/`. Changed item sets or generation settings are refused in the same results folder, and
so is a changed GPU type within a model (`--allow-hardware-change` overrides; report it).

## Results layout
```
results/manifests/{items,runs,builds,logs}/  parity__*.json  datasets.json
results/imatrix/<model>/{neutral,safety}.{txt,gguf}
results/raw_outputs/<run_id>/<task>.jsonl    text, tokens, token logprobs
results/logprobs/<run_id>/<task>.jsonl       option logprobs (cloze, unconditional, lettered)
results/verdicts/<scorer>/<run_id>/          WildGuard / judge / toxicity
results/annotation/<task>/                   blinded sheets, private key, design
results/metrics/*.csv                        comparisons, calibration(_deltas), bbq, prob_drift, tool_error
results/paper_artifacts/                     PNG figures, LaTeX tables
```

## Method notes
- Both engines receive identical token ids; tokenizer/template parity is checked and recorded.
- Greedy decoding only. MCQ "confidence" is a softmax over option scores, not a true model probability.
- Temperature scaling and recentring are reported next to raw values, never instead of them.
- Without human labels the tool-error table uses a judge as a **proxy**, and labels it so.
- HaluEval here is multiple-choice logprob evaluation, not free-form hallucination.
- Lettered scoring is skipped for items with more than 6 options (some TruthfulQA items).
- Backend, threads and offload are logged, but there is no automatic CPU-versus-CUDA arm.
- Judges and the toxicity model download from the Hub at their latest revision; record the revision you used.

## Troubleshooting
- **Dataset fails to load:** Hub datasets move or drop script loaders; edit candidates in `src/eval/datasets.py`.
- **`gguf_runner exited`:** usually out of memory; see `results/manifests/logs/`.
- **Non-finite logits:** fp16 overflow (possible with Gemma). Use bf16 (`hf_dtype`, and `outtype` in `convert_to_f16`) and report it.
- **Conversion fails:** check `external/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt` (do not replace torch).
- **Tests:** `LLAMA_CPP_DIR=external/llama.cpp GGUF_RUNNER=external/gguf_runner python -m pytest -q tests`

## Safety
Outputs may contain harmful text. Keep them access-controlled and get ethics advice before annotation.
