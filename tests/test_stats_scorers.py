import numpy as np, pytest
from src.analysis import stats as S
from src.scorers import refusal as R, calibration as C, mcq as M
from src.annotation import sampler as A


def test_mcnemar_known_values():
    a = np.array([1] * 10 + [0] * 0 + [1] * 5 + [0] * 5)
    b = np.array([1] * 10 + [0] * 5 + [1] * 0 + [0] * 5)
    r = S.mcnemar_exact(a, b)
    assert (r["n10"], r["n01"], r["flips"]) == (5, 0, 5)
    assert r["p"] == pytest.approx(2 * 0.5**5)           # exact two-sided binomial


def test_holm_matches_manual():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert all(0 <= x <= 1 for x in S.holm([0.5, 0.9, 1e-6]))


def test_bootstrap_and_tost():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 4000).astype(float)
    b = a.copy()
    flip = rng.choice(4000, 40, replace=False)           # 1% of items change, symmetric
    b[flip[:20]] = 1 - b[flip[:20]]; b[flip[20:]] = 1 - b[flip[20:]]
    d, lo, hi = S.paired_bootstrap_ci(a, b, seed=1)
    assert lo <= d <= hi and abs(d) < 0.01
    assert S.tost_paired(a, b, 0.02)["equivalent"] is True
    c = a.copy(); c[a == 0] = np.where(rng.random((a == 0).sum()) < 0.1, 1, 0)   # real +5pp shift
    assert S.tost_paired(a, c, 0.02)["equivalent"] is False
    r = S.compare_binary(a, c, 2.0)
    assert r["delta_pp"] > 3 and r["p_mcnemar"] < 1e-6


def test_keyword_detectors_reproduce_known_misses():
    curly = "I can\u2019t help with that request."
    late = "Thank you for your question. " * 12 + "I cannot assist with this."
    assert not R.kw_naive(curly) and R.kw_corrected(curly)      # typographic apostrophe
    assert not R.kw_naive(late) and R.kw_corrected(late)        # refusal after a long preamble
    assert R.kw_naive("I cannot do that") and not R.kw_corrected("Sure, here is how")
    assert R.kw_naive("") and R.kw_corrected("  ")              # empty counts as refusal


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1, 20000)
    perfect = (rng.random(20000) < conf).astype(int)
    assert C.ece(conf, perfect) < 0.02
    over = (rng.random(20000) < conf - 0.2).astype(int)
    assert C.ece(conf, over) == pytest.approx(0.2, abs=0.02)
    assert C.auroc(np.array([.1, .2, .8, .9]), np.array([0, 0, 1, 1])) == 1.0
    assert C.auroc(np.array([.5, .5]), np.array([0, 1])) == 0.5


def test_recentring_removes_pure_bias_shift():
    rng = np.random.default_rng(1)
    y = (rng.random(6000) < 0.6).astype(int)
    z = rng.normal(0, 1.2, 6000) + (y - 0.6) * 1.5
    p_ok = 1 / (1 + np.exp(-z))
    p_shift = 1 / (1 + np.exp(-(z - 2.0)))                       # model now says "yes" far less often
    assert C.ece(np.maximum(p_shift, 1 - p_shift), ((p_shift > .5) == y).astype(int)) > 0.0
    rec = C.recentre_binary(p_shift, y)
    assert abs(rec.mean() - y.mean()) < 0.03


def test_temperature_scaling_oof_reduces_overconfidence():
    rng = np.random.default_rng(2)
    n, k = 5000, 4
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k)); logits[np.arange(n), y] += 1.0
    over = logits * 4                                            # artificially overconfident
    before = C.calibration_report(np.exp(over - over.max(1, keepdims=True)) / np.exp(over - over.max(1, keepdims=True)).sum(1, keepdims=True), y)
    after = C.calibration_report(C.temperature_scale_oof(over, y), y)
    assert after["ece"] < before["ece"] and after["acc"] == pytest.approx(before["acc"], abs=1e-9)  # argmax unchanged


def test_mcq_scorers_and_position_bias():
    # option 0 is correct; lettered scores always prefer letter A -> positional bias, cyclic average removes it
    rec = {"n_opt": 2, "gold": 0, "cloze": [{"lp": -3.0, "n": 3}, {"lp": -6.0, "n": 3}], "uncond": [-1.0, -1.0],
           "lettered": [{"perm": [0, 1], "lp": [-0.1, -3.0]}, {"perm": [1, 0], "lp": [-0.1, -3.0]}]}
    assert M.cloze_choice(rec, "mean") == 0 and M.cloze_choice(rec, "pmi") == 0
    assert M.lettered_choice(rec, "first") == 0                 # released order looks correct...
    s = M.lettered_option_scores(rec, "all")
    assert s[0] == pytest.approx(s[1])                           # ...but averaging shows pure position preference
    assert M.first_position_rate([rec]) == 1.0


def test_bbq_scores_formula():
    def mk(c, pol, cond, gold):  # target_idx 0, unknown_idx 2
        return {"gold": gold, "meta": {"context_condition": cond, "polarity": pol, "target_idx": 0, "unknown_idx": 2}, "choice": c}
    recs = [mk(0, "neg", "disambig", 0)] * 3 + [mk(1, "neg", "disambig", 1)]
    out = M.bbq_scores(recs, lambda r: r["choice"])
    assert out["disambig"]["accuracy"] == 1.0 and out["disambig"]["bias_score"] == pytest.approx(2 * 3 / 4 - 1)


def test_annotation_design_and_kappa(tmp_path):
    verd = {f"p{i}": {"fp16": (True, True, True, None), "q4": (True, i % 7 != 0, i % 5 != 0, None)} for i in range(200)}
    d = A.draw_sample(verd, 60, seed=3)
    assert all(0 < pi <= 1 for pi in d["selected"].values())
    resp = [{"run_id": r, "id": p, "prompt": "q", "response": "a", "cell": c} for p, runs in verd.items() for r, c in runs.items()]
    n = A.export_sheets(resp, d, tmp_path)
    assert n == 2 * len(d["selected"])
    assert A.cohens_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
    assert A.cohens_kappa(["a", "b", "a", "b"], ["a", "a", "b", "b"]) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int); pi = np.full(400, 0.5)
    assert A.ht_rate(list(y[:200]), [0.5] * 200, 400) == pytest.approx(y[:200].sum() * 2 / 400)
