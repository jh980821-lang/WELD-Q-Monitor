"""위치 이력(용접 위치별 과거 불량률)만 쓰는 비교 기준.

목적: 파형 모델(RF)이 '어느 위치가 불량이 잦은가'라는 이력 정보보다 얼마나 더 나은지 확인한다.
  - 위험 점수 = 그 용접 위치(spot)의 과거 불량률. 학습에 없던 위치는 학습분 전체 불량률을 대입.
  - 개발셋 OOF: train.py 와 같은 차체 그룹 5-fold 에서 각 폴드의 '학습 차체'만으로 불량률 계산
  - 시험 점수: 개발셋 전체로 계산한 불량률
  - 같은 검사 예산(RF 제안 기준이 시험에서 재검사한 점수 개수)에서 기대 검출 수를 비교.
    점수가 같은 동점 묶음이 예산 경계에 걸리면 그 묶음에서 무작위로 고른다고 보고 기대값을 쓴다.

실행: python -m src.baseline_spot   (src.train 이 끝날 때도 자동 실행)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .data_loader import build_dataset
from .inspection import ProcessParams, recommend


def spot_history_scores(dev_meta: pd.DataFrame, test_meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = dev_meta["fault"].to_numpy()
    groups = dev_meta["car_body"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)  # train.py 와 동일한 폴드
    oof = np.zeros(len(dev_meta))
    for tr, va in cv.split(np.zeros(len(y)), y, groups):
        t = dev_meta.iloc[tr]
        rate, overall = t.groupby("spot")["fault"].mean(), t["fault"].mean()
        oof[va] = dev_meta.iloc[va]["spot"].map(rate).fillna(overall).to_numpy()
    rate, overall = dev_meta.groupby("spot")["fault"].mean(), dev_meta["fault"].mean()
    test = test_meta["spot"].map(rate).fillna(overall).to_numpy()
    return oof, test


def expected_detections(y: np.ndarray, score: np.ndarray, budget: int) -> dict:
    """점수 상위 budget 개를 검사할 때 기대 검출 수 (경계 동점은 무작위 추출 기댓값)."""
    y, score = np.asarray(y), np.asarray(score)
    cut = np.sort(score)[::-1][budget - 1]
    above, tie = score > cut, score == cut
    need = budget - int(above.sum())
    exp = y[above].sum() + need * y[tie].sum() / tie.sum()
    return {"expected_detected": float(exp), "n_above_cut": int(above.sum()), "faults_above_cut": int(y[above].sum()),
            "tie_size": int(tie.sum()), "tie_faults": int(y[tie].sum()), "picked_from_tie": need}


def main() -> pd.DataFrame:
    data = build_dataset()
    m = data.meta
    dev, test = m[m.split == "dev"].reset_index(drop=True), m[m.split == "test"].reset_index(drop=True)
    oof_spot, test_spot = spot_history_scores(dev, test)

    pr = pd.read_csv(C.RESULT_DIR / "predictions.csv")
    rf = pr[(pr.model == "RandomForest") & (pr.feature_set == "full")]
    rf_oof = rf[rf.split == "dev_oof"].set_index("row_id").loc[dev.row_id]
    rf_test = rf[rf.split == "test"].set_index("row_id").loc[test.row_id]
    thr = float(recommend(rf_oof.fault.values, rf_oof.score.values, ProcessParams(), min_recall=0.7)["threshold"])
    flagged = rf_test.score.values >= thr
    budget = int(flagged.sum())                              # RF 제안 기준의 시험 재검사 수 (97점)
    yt = test.fault.to_numpy()

    spot_exp = expected_detections(yt, test_spot, budget)
    rows = [
        {"method": "무작위 샘플링", "oof_ap": dev.fault.mean(), "test_ap": yt.mean(), "budget": budget,
         "expected_detected": budget * yt.mean()},
        {"method": "위치 이력(위치별 과거 불량률)", "oof_ap": average_precision_score(dev.fault, oof_spot),
         "test_ap": average_precision_score(yt, test_spot), "budget": budget, **spot_exp},
        {"method": "RandomForest (파형 특징, 검출률≥70% 기준)", "oof_ap": average_precision_score(rf_oof.fault, rf_oof.score),
         "test_ap": average_precision_score(yt, rf_test.score), "budget": budget,
         "expected_detected": float(yt[flagged].sum()), "threshold": thr},
    ]
    out = pd.DataFrame(rows)
    rand = out.loc[0, "expected_detected"]
    out["lift_vs_random"] = out["expected_detected"] / rand
    out["n_test_fault"] = int(yt.sum())
    out.to_csv(C.RESULT_DIR / "baseline_spot_history.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(out[["method", "oof_ap", "test_ap", "budget", "expected_detected", "lift_vs_random"]].round(4).to_string())
    return out


if __name__ == "__main__":
    main()
