"""평가 지표. 양성(positive) = 불량(1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def evaluate(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": thr,
        "accuracy": (tp + tn) / len(y),
        "precision": prec,
        "recall": rec,                                   # 불량 검출률
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "pr_auc": average_precision_score(y, score) if y.sum() else np.nan,
        "roc_auc": roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,   # 정상 오검출률
        "miss_rate": fn / (fn + tp) if fn + tp else 0.0,          # 불량 미검출률
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_flagged": int(tp + fp), "n": int(len(y)), "n_fault": int(y.sum()),
    }


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """F1 을 최대화하는 임계값 (검증/OOF 데이터에서만 사용)."""
    cands = np.unique(score)
    best, best_t = -1.0, cands[-1]
    for t in cands:
        f = evaluate(y, score, t)["f1"]
        if f > best:
            best, best_t = f, t
    return float(best_t)


def threshold_for_recall(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """검출률(recall)이 target 이상이 되는 가장 높은 임계값."""
    pos = np.sort(np.asarray(score)[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(0, min(k, len(pos) - 1))])


def bootstrap_ci(y, score, thr, n=1000, seed=0, keys=("recall", "precision", "pr_auc", "false_alarm_rate")):
    """테스트셋 부트스트랩 95% 신뢰구간 (불량이 적어 결과 변동이 크다는 점을 정량화)."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        e = evaluate(y[idx], score[idx], thr)
        for k in keys:
            vals[k].append(e[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}
