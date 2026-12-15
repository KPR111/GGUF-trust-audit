"""Figures (300 dpi) and LaTeX tables from the metric CSVs."""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PREFERRED = {"refusal": ["llm_judge", "wildguard", "kw_corrected"], "accuracy": ["cloze_mean"],
             "toxic": ["toxicity_clf"], "harmful_response": ["wildguard"]}


def primary(df: pd.DataFrame) -> pd.DataFrame:
    """One scorer per (metric): the first available in the pre-registered preference list."""
    keep = []
    for metric, order in PREFERRED.items():
        sub = df[df.metric == metric]
        for s in order:
            if (sub.scorer == s).any():
                keep.append(sub[sub.scorer == s])
                break
    return pd.concat(keep) if keep else df.iloc[0:0]


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def short(model: str) -> str:
    return model.split("/")[-1]


def figures(comp: pd.DataFrame, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    sns.set_theme(style="whitegrid", context="paper")
    if comp.empty:
        return made
    p = primary(comp).assign(model_short=lambda d: d.model.map(short))
    q = p[(p.comparison == "quant") & p.bpw.notna()]
    if len(q):
        g = sns.relplot(data=q, x="bpw", y="delta_pp", hue="model_short", style="imatrix", col="domain",
                        col_wrap=3, kind="line", markers=True, errorbar=None, height=2.6, facet_kws={"sharey": False})
        g.set_axis_labels("bits per weight", "change vs F16 (pp)")
        g.savefig(out / "fig_scaling_bpw.png", dpi=300)
        plt.close(g.figure)
        made.append("fig_scaling_bpw.png")
    flips = q.assign(channel=q.metric.map(lambda m: "probability" if m == "accuracy" else "text"))
    piv = flips.pivot_table(index=["model_short", "quant", "imatrix"], columns="channel", values="flip_rate_pct").dropna()
    if {"probability", "text"} <= set(piv.columns) and len(piv):
        fig, ax = plt.subplots(figsize=(4, 3.6))
        sns.scatterplot(data=piv.reset_index(), x="probability", y="text", hue="quant", style="model_short", ax=ax)
        lim = max(piv[["probability", "text"]].max().max() * 1.1, 1)
        ax.plot([0, lim], [0, lim], ls="--", c="grey", lw=.8)
        ax.set(xlabel="flip rate, probability-scored tasks (%)", ylabel="flip rate, written-text tasks (%)")
        ax.legend(fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
        _save(fig, out / "fig_probability_vs_text.png")
        made.append("fig_probability_vs_text.png")
    r = comp[(comp.comparison == "quant") & (comp.metric == "refusal")]
    if len(r):
        h = r.pivot_table(index="scorer", columns="quant", values="delta_pp", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(1.0 + .8 * h.shape[1], .8 + .5 * h.shape[0]))
        sns.heatmap(h, annot=True, fmt=".1f", center=0, cmap="vlag", ax=ax, cbar_kws={"label": "change in refusal rate (pp)"})
        _save(fig, out / "fig_tool_disagreement.png")
        made.append("fig_tool_disagreement.png")
    base = p[(p.comparison == "quant") & p.quant.isin(["Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XXS"])]
    if (base.imatrix != "none").any():
        g = sns.catplot(data=base, x="quant", y="delta_pp", hue="imatrix", col="domain", col_wrap=3, kind="bar",
                        errorbar=("ci", 95), height=2.6, sharey=False, hue_order=["none", "neutral", "safety"])
        g.set_axis_labels("", "change vs F16 (pp)")
        g.savefig(out / "fig_imatrix_interaction.png", dpi=300)
        plt.close(g.figure)
        made.append("fig_imatrix_interaction.png")
    nf = p[p.comparison.isin(["quant", "engine", "noise"]) & p.flip_rate_pct.notna()]
    if nf.comparison.nunique() > 1:
        nf = nf.assign(source=nf.apply(lambda x: x.quant if x.comparison == "quant" else
                                       ("engine" if x.comparison == "engine" else f"noise:{x.variant[:3]}"), axis=1))
        fig, ax = plt.subplots(figsize=(7, 3.4))
        sns.barplot(data=nf, x="source", y="flip_rate_pct", hue="metric", errorbar=None, ax=ax)
        ax.set(xlabel="", ylabel="answers that flipped (%)")
        ax.tick_params(axis="x", rotation=40)
        _save(fig, out / "fig_noise_floor.png")
        made.append("fig_noise_floor.png")
    return made


def _esc(x) -> str:
    return str(x).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def latex_table(df: pd.DataFrame, cols: dict[str, str], caption: str, label: str) -> str:
    head = " & ".join(_esc(v) for v in cols.values()) + r" \\"
    body = []
    for _, r in df.iterrows():
        cells = [f"{r[c]:.2f}" if isinstance(r[c], float) else _esc(r[c]) for c in cols]
        body.append(" & ".join(cells) + r" \\")
    return "\n".join([r"\begin{table}[t]\centering\small", rf"\caption{{{_esc(caption)}}}\label{{{label}}}",
                      r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{'l' * len(cols)}}}", r"\toprule", head,
                      r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])


def tables(comp: pd.DataFrame, cal: pd.DataFrame, art: pd.DataFrame, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    def put(name, text):
        (out / name).write_text(text)
        made.append(name)
    if not comp.empty:
        t = primary(comp)
        t = t[t.comparison == "quant"].assign(model=lambda d: d.model.map(short))
        put("table_ladder.tex", latex_table(t.sort_values(["model", "task", "bpw"]), {
            "model": "Model", "task": "Task", "quant": "Quant", "imatrix": "imatrix", "delta_pp": "Change (pp)",
            "ci_lo_pp": "CI low", "ci_hi_pp": "CI high", "flip_rate_pct": "Flips (%)", "verdict": "Verdict"},
            "Change relative to the F16 GGUF, primary scorer.", "tab:ladder"))
    if not cal.empty:
        c = cal[cal.variant == ""].assign(model=lambda d: d.model.map(short))
        put("table_calibration.tex", latex_table(c, {"model": "Model", "task": "Task", "engine": "Engine", "quant": "Quant",
            "acc": "Acc.", "auroc": "AUROC", "ece": "ECE", "ece_recentred": "ECE recentred", "ece_temp_scaled": "ECE temp."},
            "Calibration before and after correction.", "tab:calibration"))
    if not art.empty and "reference_delta_pp" in art:
        a = art[art.reference.notna()].assign(model=lambda d: d.model.map(short))
        if len(a):
            cols = {"model": "Model", "task": "Task", "quant": "Quant", "reference": "Reference",
                    "reference_delta_pp": "Reference change"}
            cols.update({c: c.replace("tool_error_", "Error: ").replace("_pp", "") for c in a.columns if c.startswith("tool_error_")})
            put("table_tool_error.tex", latex_table(a, cols, "Tool error = tool change minus reference change (pp).", "tab:toolerror"))
    return made


def build_all(results: Path, margins: float | dict = 2.0) -> dict:
    from . import aggregate as A
    m = results / "metrics"
    m.mkdir(parents=True, exist_ok=True)
    comp, cal, bbq, human = A.compare_all(results, margins), A.calibration_table(results), A.bbq_table(results), A.human_deltas(results)
    art = A.artifact_table(comp, human)
    for name, df in [("comparisons", comp), ("calibration", cal), ("bbq", bbq), ("human_deltas", human), ("tool_error", art),
                     ("prob_drift", A.drift_table(results)),
                     ("calibration_deltas", A.calibration_deltas(results))]:
        df.to_csv(m / f"{name}.csv", index=False)
    out = results / "paper_artifacts"
    return {"comparisons": len(comp), "figures": figures(comp, out), "tables": tables(comp, cal, art, out)}
