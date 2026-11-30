"""Metrics harness: operating-point rule, recall at fixed FPR, precision, PR-AUC.

Operating-point rule (proposal): threshold = 99.9th percentile of VALIDATION LEGITIMATE (label 0) scores.
A message is flagged when score > threshold. The threshold is chosen on validation only and then
frozen; the same rule is applied to every model, and the REALIZED test/stress FPR is always reported.
Note: with ~1.6k validation legit emails, the 99.9th percentile is set by the top ~2 scores, so the
threshold is coarse; `n_val_legit` is returned so reports can state this.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET_FPR = 0.001


def threshold_from_validation(val_scores, val_labels, fpr: float = TARGET_FPR) -> float:
    """(1 - fpr) quantile of validation legit scores ('higher' interpolation => val FPR <= fpr)."""
    s = np.asarray(val_scores, float)[np.asarray(val_labels) == 0]
    if len(s) == 0:
        raise ValueError("no legitimate validation scores")
    return float(np.quantile(s, 1.0 - fpr, method="higher"))


def confusion_at(scores, labels, thr: float) -> dict:
    s, y = np.asarray(scores, float), np.asarray(labels)
    pred = s > thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float:
    """Expected precision if the deployment prevalence were `prevalence` (proposal: 1% and 0.1%)."""
    tp, fp = recall * prevalence, fpr * (1 - prevalence)
    return float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")


def evaluate(scores, labels, thr: float, prevalences=(0.01, 0.001)) -> dict:
    """All headline metrics at a frozen threshold."""
    y, s = np.asarray(labels), np.asarray(scores, float)
    c = confusion_at(s, y, thr)
    npos, nneg = c["tp"] + c["fn"], c["fp"] + c["tn"]
    recall = c["tp"] / npos if npos else float("nan")
    fpr = c["fp"] / nneg if nneg else float("nan")
    prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else float("nan")
    out = dict(threshold=float(thr), n=int(len(y)), n_pos=int(npos), n_neg=int(nneg), **c,
               recall=recall, realized_fpr=fpr, precision=prec,
               pr_auc=float(average_precision_score(y, s)) if 0 < npos < len(y) else float("nan"),
               roc_auc=float(roc_auc_score(y, s)) if 0 < npos < len(y) else float("nan"),
               observed_prevalence=npos / len(y))
    out["precision_at_prevalence"] = {str(p): precision_at_prevalence(recall, fpr, p) for p in prevalences}
    return out


def evaluate_validation_rule(val_scores, val_labels, eval_scores, eval_labels, fpr: float = TARGET_FPR) -> dict:
    """Set threshold on validation, then evaluate `eval_*` at that frozen threshold."""
    thr = threshold_from_validation(val_scores, val_labels, fpr)
    res = evaluate(eval_scores, eval_labels, thr)
    res["target_fpr"] = fpr
    res["n_val_legit"] = int((np.asarray(val_labels) == 0).sum())
    return res
