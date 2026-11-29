"""전자공학 기반 특징 추출.

[물리적 배경 - 줄열]  Q = ∫ I(t)^2 · R(t) dt
  저항 점용접은 두 전극 사이 판재의 접촉저항·벌크저항에서 발생하는 줄열로 너깃(nugget)을 만든다.
  - 전류(I): 열량에 제곱으로 기여 → 크기(RMS)·통전 시간이 중요
  - 전압(V): 정전류 제어 시 V ≈ I·R 이므로 '동저항(dynamic resistance)' 변화를 간접 반영
  - 가압력(F): 접촉저항과 판재 밀착을 결정. 부족하면 날림(expulsion), 과하면 너깃 축소

[정규화 데이터 주의]
  원본은 변수별 min-max 정규화( x' = (x - a) / b, b>0 )된 값이다. a, b 를 모르므로
  V'/I' 는 저항이 아니고, V'·I' 는 전력이 아니며, Σ I'^2 은 줄열이 아니다.
  대신 양의 아핀 변환에 '불변'이거나 '같은 변수끼리 비교 가능한' 특징을 사용한다.
    - 상관계수, 기울기의 부호, 파형 모양 → 아핀 변환에 불변
    - 평균/RMS/Peak/표준편차 → 모든 샘플에 같은 a, b 가 적용되므로 샘플 간 '상대 비교'는 유효
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import WeldData

SHORT = {"voltage": "v", "current": "i", "force": "f"}
EDGE = 10  # 상승/하강 기울기를 계산할 구간 길이(스텝)


def _seg_stats(s: np.ndarray, prefix: str) -> dict:
    """한 구간 파형의 기본 통계 특징."""
    if len(s) < 3:
        return {f"{prefix}_{k}": np.nan for k in
                ["mean", "rms", "peak", "std", "rise", "fall", "trend", "tv"]}
    d = np.diff(s)
    t = np.arange(len(s))
    core = slice(min(EDGE, len(s) - 2), max(len(s) - EDGE, min(EDGE, len(s) - 2) + 2))
    trend = np.polyfit(t[core], s[core], 1)[0] if len(s[core]) >= 2 else np.nan
    return {
        f"{prefix}_mean": s.mean(),                         # 평균 레벨
        f"{prefix}_rms": np.sqrt(np.mean(s ** 2)),          # 실효값 (열량 관련 크기 지표)
        f"{prefix}_peak": s.max(),                          # 최대값
        f"{prefix}_std": s.std(),                           # 변동성
        f"{prefix}_rise": d[:EDGE].mean(),                  # 통전 초기 상승 기울기 [/step]
        f"{prefix}_fall": d[-EDGE:].mean(),                 # 통전 말기 기울기 [/step]
        f"{prefix}_trend": trend * 100,                     # 정상구간 선형 추세 [/100 step] (동저항 변화 경향)
        f"{prefix}_tv": np.abs(d).sum() / len(s),           # 파형 변화량(Total Variation / 길이)
    }


def static_features(data: WeldData) -> pd.DataFrame:
    """샘플 하나만 보고 계산하는 특징 (다른 샘플 정보 불필요 → 데이터 누출 없음)."""
    rows = []
    V, I, F = data.signals["voltage"], data.signals["current"], data.signals["force"]
    for k, m in enumerate(data.meta.itertuples(index=False)):
        L, p1, p2 = int(m.length), int(m.p1_end), int(m.p2_start)
        r = {}
        for name, x in (("v", V[k]), ("i", I[k])):
            r.update(_seg_stats(x[p2:L], f"{name}2"))       # 본 용접(2단계)
            s1 = x[:p1]
            r[f"{name}1_mean"] = s1.mean() if p1 > 0 else np.nan  # 예열(1단계)
            r[f"{name}1_peak"] = s1.max() if p1 > 0 else np.nan
        v2, i2 = V[k][p2:L], I[k][p2:L]
        r["vi_corr"] = np.corrcoef(v2, i2)[0, 1] if v2.std() > 0 and i2.std() > 0 else np.nan
        # 같은 변수 내 비율(모양 지표): 2단계 RMS 대비 1단계 평균 → 단위 무관
        r["v_p1_p2_ratio"] = r["v1_mean"] / r["v2_rms"] if r["v2_rms"] > 0 else np.nan
        r["i_p1_p2_ratio"] = r["i1_mean"] / r["i2_rms"] if r["i2_rms"] > 0 else np.nan
        # 통전 구간 길이 (용접 스케줄) - 주의: 대부분의 위치에서는 통전 길이가 일정하지만
        # 같은 위치에도 여러 스케줄이 있을 수 있다 (정제 후 158개 위치 중 22곳·372점은 길이가 둘 이상)
        r["p1_duration"] = p1
        r["p2_duration"] = L - p2
        # 가압력
        f = F[k]
        if f.max() == 0:  # 가압력 신호 전체 결측
            r.update({"f_mean": np.nan, "f_std": np.nan, "f_range": np.nan, "f_dropout": np.nan})
            r["f_missing"] = 1
        else:
            Lf = int(m.force_length)
            fs = f[:Lf]
            valid = fs[fs > 0]
            r["f_mean"] = valid.mean()
            r["f_std"] = valid.std()                         # 가압력 편차
            r["f_range"] = valid.max() - valid.min()
            r["f_dropout"] = int((fs == 0).sum())            # 신호 중간 0값(측정 누락) 개수
            r["f_missing"] = 0
        rows.append(r)
    return pd.DataFrame(rows)


class SpotReference:
    """용접 위치(spot)별 '정상 기준 파형(골든 파형)'과 현재 파형의 편차 특징.

    - 학습 데이터의 '정상' 샘플만으로 spot별 평균 파형을 만든다 (불량 정보 사용 X).
    - 같은 spot 의 정상 파형을 시간축 정렬 없이 시점별로 평균해 비교한다. 대부분의 위치에서는 통전 길이가
      일정하지만 같은 위치에도 여러 스케줄이 있을 수 있다(정제 후 22개 위치·372점, 시험 397점 중 66점이
      개발셋 정상 파형의 길이가 여러 개인 위치에 속함). 이때 기준파형과의 편차에는 스케줄 차이도 포함될 수 있다.
      스케줄별 정렬 기준파형은 후속 실험으로 둔다.
    - 학습 샘플 자신의 파형이 기준에 섞이면 편차가 작게 나와 과적합되므로
      학습 데이터에는 Leave-One-Out 평균(자기 자신 제외)을 사용한다.
    - 학습에 없던 spot 은 '같은 길이를 가진 정상 파형 평균'으로 대체한다.
    """

    SIGS = ("voltage", "current", "force")

    def fit(self, data: WeldData) -> "SpotReference":
        m = data.meta
        normal = (m["fault"] == 0).to_numpy()
        self.sum_, self.cnt_, self.len_sum_, self.len_cnt_ = {}, {}, {}, {}
        for s in self.SIGS:
            X = data.signals[s].astype(np.float64)
            ok = normal & ((m["force_missing"] == 0).to_numpy() if s == "force" else True)
            for key, grp in (("spot", m["spot"]), ("len", m["length"])):
                df = pd.DataFrame({"g": grp[ok].to_numpy()})
                sums, cnts = {}, {}
                for g, idx in df.groupby("g").groups.items():
                    rows = np.where(ok)[0][list(idx)]
                    sums[g] = X[rows].sum(0)
                    cnts[g] = len(rows)
                if key == "spot":
                    self.sum_[s], self.cnt_[s] = sums, cnts
                else:
                    self.len_sum_[s], self.len_cnt_[s] = sums, cnts
        # 정상 기준 대비 '전형적인' 편차 크기 (spot 별 중앙값) → 비율 특징 정규화용
        self.typ_ = {s: {} for s in self.SIGS}
        dev = self._deviation(data, loo=True)
        tmp = m[["spot"]].copy()
        for s in self.SIGS:
            tmp[s] = dev[f"{SHORT[s]}_ref_rmse"].to_numpy()
            med = tmp[normal].groupby("spot")[s].median()
            self.typ_[s] = med.to_dict()
            self.typ_[s]["__global__"] = float(np.nanmedian(tmp.loc[normal, s]))
        return self

    def reference(self, s: str, spot: int, length: int, exclude: np.ndarray | None = None):
        """spot 의 정상 기준 파형. exclude 가 주어지면 그 파형을 평균에서 뺀다(LOO)."""
        if spot in self.sum_[s]:
            tot, n = self.sum_[s][spot], self.cnt_[s][spot]
        elif length in self.len_sum_[s]:
            tot, n = self.len_sum_[s][length], self.len_cnt_[s][length]
        else:
            return None
        if exclude is not None:
            if n <= 1:
                return None
            tot, n = tot - exclude, n - 1
        return tot / n

    def _deviation(self, data: WeldData, loo: bool) -> pd.DataFrame:
        m = data.meta
        out = {f"{SHORT[s]}_ref_{k}": np.full(len(m), np.nan) for s in self.SIGS for k in ("rmse", "maxdev", "corr")}
        for s in self.SIGS:
            X = data.signals[s].astype(np.float64)
            for k, r in enumerate(m.itertuples(index=False)):
                if s == "force" and r.force_missing:
                    continue
                excl = X[k] if (loo and r.fault == 0) else None
                ref = self.reference(s, r.spot, r.length, excl)
                if ref is None:
                    continue
                L = int(r.length) if s != "force" else max(int(r.force_length), 1)
                a, b = X[k][:L], ref[:L]
                diff = a - b
                out[f"{SHORT[s]}_ref_rmse"][k] = np.sqrt(np.mean(diff ** 2))
                out[f"{SHORT[s]}_ref_maxdev"][k] = np.abs(diff).max()
                if a.std() > 0 and b.std() > 0:
                    out[f"{SHORT[s]}_ref_corr"][k] = np.corrcoef(a, b)[0, 1]
        return pd.DataFrame(out)

    def transform(self, data: WeldData, is_train: bool = False) -> pd.DataFrame:
        dev = self._deviation(data, loo=is_train)
        for s in self.SIGS:
            typ = data.meta["spot"].map(self.typ_[s]).fillna(self.typ_[s]["__global__"]).to_numpy()
            dev[f"{SHORT[s]}_ref_ratio"] = dev[f"{SHORT[s]}_ref_rmse"] / np.maximum(typ, 1e-6)
        return dev


LENGTH_FEATURES = ["p1_duration", "p2_duration"]


def feature_matrix(data: WeldData, static: pd.DataFrame, ref: SpotReference,
                   is_train: bool, drop_length: bool = False) -> pd.DataFrame:
    X = pd.concat([static.reset_index(drop=True), ref.transform(data, is_train)], axis=1)
    if drop_length:
        X = X.drop(columns=LENGTH_FEATURES)
    return X


# 면접/보고서용 특징 설명 사전
FEATURE_DESC = {
    "mean": "구간 평균 레벨", "rms": "실효값(RMS)", "peak": "최대값", "std": "표준편차",
    "rise": "통전 초기 상승 기울기", "fall": "통전 말기 기울기", "trend": "본 용접 구간 선형 추세",
    "tv": "파형 변화량(Total Variation)", "vi_corr": "전압-전류 상관계수",
    "ref_rmse": "spot 정상 기준파형 대비 RMSE", "ref_maxdev": "기준파형 대비 최대 편차",
    "ref_corr": "기준파형과의 상관계수", "ref_ratio": "기준 편차 / spot 전형 편차",
    "p1_duration": "예열 통전 길이", "p2_duration": "본 용접 통전 길이",
    "f_mean": "가압력 평균", "f_std": "가압력 편차", "f_range": "가압력 범위",
    "f_dropout": "가압력 신호 누락 스텝 수", "f_missing": "가압력 신호 전체 결측 여부",
}


def describe_feature(name: str) -> str:
    sig = {"v": "전압", "i": "전류", "f": "가압력"}
    if name in FEATURE_DESC:
        return FEATURE_DESC[name]
    head, _, tail = name.partition("_")
    if tail.startswith("ref_"):
        return f"{sig.get(head[0], head)} {FEATURE_DESC.get(tail, tail)}"
    if head in ("v2", "i2", "v1", "i1"):
        phase = "본 용접" if head[1] == "2" else "예열"
        return f"{sig[head[0]]}({phase}) {FEATURE_DESC.get(tail, tail)}"
    if head in ("v", "i") and tail == "p1_p2_ratio":
        return f"{sig[head]} 예열/본용접 레벨 비"
    return name
