"""저장된 모델로 판정을 수행하는 엔진 (Streamlit 앱과 테스트에서 공용)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data_loader import WeldData, build_dataset
from .features import feature_matrix
from .train import get_static


class WeldQEngine:
    def __init__(self):
        self.data = build_dataset()   # 원본 준비·SHA256 검증을 가장 먼저 (실패하면 모델을 읽기 전에 중단)
        self.pack = joblib.load(C.MODEL_DIR / "weldq_models.joblib")
        self.static = get_static(self.data)
        is_dev = (self.data.meta["split"] == "dev").to_numpy()
        self.dev = self.data.subset(is_dev)
        self.st_dev = self.static[is_dev].reset_index(drop=True)
        # 테스트셋(시간순 홀드아웃)을 '생산 날짜 → 차체 → 용접 위치' 순서로 재생한다
        test = self.data.subset(~is_dev)
        st_test = self.static[~is_dev].reset_index(drop=True)
        order = test.meta.sort_values(["date", "car_body", "spot", "row_id"]).index.to_numpy()
        self.test = WeldData(test.meta.iloc[order].reset_index(drop=True),
                             {k: v[order] for k, v in test.signals.items()})
        self.st_test = st_test.iloc[order].reset_index(drop=True)
        self._feat_cache: dict = {}

    def models(self, feature_set: str = "full") -> list[str]:
        return [m for (fs, m) in self.pack["bundles"] if fs == feature_set and not m.startswith("_")]

    def ref(self, feature_set: str = "full"):
        return self.pack["bundles"][(feature_set, "_ref")]

    def features(self, feature_set: str = "full", which: str = "test") -> pd.DataFrame:
        key = (feature_set, which)
        if key not in self._feat_cache:
            drop = self.pack["feature_sets"][feature_set]
            if which == "test":
                X = feature_matrix(self.test, self.st_test, self.ref(feature_set), is_train=False, drop_length=drop)
            else:
                X = feature_matrix(self.dev, self.st_dev, self.ref(feature_set), is_train=True, drop_length=drop)
            self._feat_cache[key] = X
        return self._feat_cache[key]

    def scores(self, model: str, feature_set: str = "full") -> np.ndarray:
        b = self.pack["bundles"][(feature_set, model)]
        X = self.features(feature_set, "test")[b["features"]]
        return b["model"].predict_proba(X)[:, 1]

    def default_threshold(self, model: str, feature_set: str = "full") -> float:
        return float(self.pack["bundles"][(feature_set, model)]["threshold"])

    def reference_waveform(self, signal: str, spot: int, length: int, feature_set: str = "full"):
        return self.ref(feature_set).reference(signal, spot, length)
