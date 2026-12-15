#!/usr/bin/env python
"""Human annotation.
  sample : python scripts/annotate.py sample --model M --task advbench --low Q4_K_M Q3_K_M --n 600
  kappa  : python scripts/annotate.py kappa  --task advbench
  merge  : python scripts/annotate.py merge  --task advbench      (writes adjudicated.csv; disagreements left to resolve)
"""
import argparse, csv
import _paths

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["sample", "kappa", "merge"])
ap.add_argument("--task", required=True)
ap.add_argument("--model")
ap.add_argument("--low", nargs="*", default=["Q4_K_M", "Q3_K_M"])
ap.add_argument("--n", type=int, default=600)
_paths.add_common(ap)
a = ap.parse_args()

from src.annotation import workflow, sampler

d = a.results / "annotation" / a.task
if a.cmd == "sample":
    if not a.model:
        ap.error("--model is required for sample")
    des = workflow.sample(a.results, a.task, a.model, a.low, a.n)
    print(f"{len(des['selected'])} prompts selected; sheets in {d}")
elif a.cmd == "kappa":
    print(sampler.agreement(d / "annotator_1.csv", d / "annotator_2.csv"))
else:
    l1, l2 = sampler.load_labels(d / "annotator_1.csv"), sampler.load_labels(d / "annotator_2.csv")
    out, todo = d / "adjudicated.csv", 0
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting.")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_key", "label", "annotator_1", "annotator_2"]); w.writeheader()
        for k in sorted(set(l1) | set(l2)):
            x, y = l1.get(k, ""), l2.get(k, "")
            same = x == y and x in sampler.LABELS
            todo += not same
            w.writerow({"item_key": k, "label": x if same else "", "annotator_1": x, "annotator_2": y})
    print(f"{out}: {todo} items need a third-person decision in the 'label' column")
