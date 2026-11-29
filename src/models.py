"""불량 판정 모델 정의.

1) RuleModel      : 정상 기준파형 대비 편차가 일정 배수 이상이면 불량 (현장 '관리한계' 방식)
2) Logistic Reg.  : 선형 모델, 계수로 해석 가능
3) Random Forest  : 비선형·특징 상호작용, 이상치에 강건
4) XGBoost        : 그래디언트 부스팅 (추가 검토 모델)
불균형 대응: 클래스 가중치(class_weight / scale_pos_weight). 하이퍼파라미터는 데이터가 작아
과적합 위험이 크므로 넓게 튜닝하지 않고 보수적인 값으로 고정했다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import SEED


class RuleModel:
    """판정 점수 = max(전압 기준편차비, 전류 기준편차비).

    '기준편차비' = 현재 파형과 spot 정상 기준파형의 RMSE / 같은 spot 정상 샘플들의 전형적 RMSE.
    즉 '평소 흔들림보다 몇 배 더 벗어났는가'. 학습할 파라미터는 없고 임계값만 검증 데이터로 정한다.
    """
    cols = ["v_ref_ratio", "i_ref_ratio"]

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        s = X[self.cols].max(axis=1).fillna(0).to_numpy()
        return np.column_stack([-s, s])  # 2열 형식만 맞춤 (확률이 아닌 점수)


def make_models(pos_weight: float) -> dict:
    return {
        "Rule": RuleModel(),
        "LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"),
                                      RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                             class_weight="balanced_subsample",
                                                             n_jobs=-1, random_state=SEED)),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                 eval_metric="aucpr", random_state=SEED, n_jobs=-1),
    }


MODEL_KR = {"Rule": "기준값 판정", "LogReg": "로지스틱 회귀", "RandomForest": "랜덤 포레스트",
            "XGBoost": "XGBoost"}
