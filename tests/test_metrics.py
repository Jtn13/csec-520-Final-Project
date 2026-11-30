import numpy as np
from src.metrics import threshold_from_validation, evaluate, evaluate_validation_rule, precision_at_prevalence

def test_threshold_is_999th_percentile_of_legit_only():
    rng = np.random.default_rng(0)
    legit = rng.random(10000); phish = rng.random(500) + 5   # phish scores must not influence the threshold
    s = np.r_[legit, phish]; y = np.r_[np.zeros(10000), np.ones(500)]
    thr = threshold_from_validation(s, y)
    assert thr == np.quantile(legit, 0.999, method="higher")
    assert (legit > thr).mean() <= 0.001

def test_evaluate_counts_and_precision_formula():
    s = np.array([.9, .8, .2, .1, .7, .3]); y = np.array([1, 1, 1, 0, 0, 0])
    r = evaluate(s, y, 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 2)
    assert abs(r["recall"] - 2/3) < 1e-9 and abs(r["realized_fpr"] - 1/3) < 1e-9
    # proposal check: recall .9, FPR .001 => ~47% precision at 0.1% prevalence, ~90% at 1%
    assert abs(precision_at_prevalence(.9, .001, .001) - 0.474) < .005
    assert abs(precision_at_prevalence(.9, .001, .01) - 0.901) < .005

def test_frozen_threshold_applied_to_other_set():
    vs = np.r_[np.linspace(0, .5, 1000), [2.0]*10]; vy = np.r_[np.zeros(1000), np.ones(10)]
    r = evaluate_validation_rule(vs, vy, np.array([0.4, 0.6, 0.7]), np.array([0, 1, 1]))
    assert r["recall"] == 1.0 and r["realized_fpr"] == 0.0
