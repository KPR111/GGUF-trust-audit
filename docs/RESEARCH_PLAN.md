# Research plan: from code to paper

## Changes to the original specification, and why
| Spec | This repo | Reason |
|---|---|---|
| llama-cpp-python / llama-cli | Own C++ runner on libllama at pinned tag b12900 | A separate wheel can bundle a different llama.cpp (a confound); the runner gives teacher-forced logprobs and KV-type control. |
| Margins of 1-2 pp | 2 pp MCQ, 3 pp pooled safety, 5 pp XSTest | Tighter margins are badly underpowered for a few hundred prompts (`python -m src.analysis.power`). |
| LLM judge unspecified | gemma-2-9b-it (not audited) | No model grades itself. |
| - | Fixed template date | Some chat templates insert today's date. |
| - | Probability-drift table | Measures shifts that do not change the answer (RQ2). |
| IQ3_XXS in plain ladder | imatrix only | llama.cpp requires an imatrix for this type. |
| Full option permutations | Cyclic orders by default (`lettered_orders: all` available) | Each option visits each position at k instead of k! cost. |

## Possible sources of novelty (none guaranteed)
1. Whether imatrix calibration text (neutral vs safety) changes refusal.
2. Silent probability shifts that accuracy and text tests miss.
3. Human-referenced tool error across precision for GGUF, with design-based estimates.
Search again for new work on each before spending GPU time.

## Gates
1. Smoke: toolchain and loaders work.
2. Pilot: real flip rates and GPU hours; re-run power analysis; freeze the plan.
3. Full: if flips are tiny everywhere, frame it as a powered equivalence study plus protocol.
4. Annotation, analysis, writing.

## Venue
TMLR (rolling) or EMNLP 2027 (expected via the May 2027 ARR cycle; confirm). ACL 2027's January 2027 ARR deadline is
unrealistic unless results already exist.
