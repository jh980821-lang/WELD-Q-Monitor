"""검사 공정 최적화 시뮬레이션 (생산기술 관점).

시나리오: AI가 '불량 의심'으로 판정한 용접점만 초음파 검사(UT)로 재검사한다.
  - 판정 임계값을 낮추면 → 불량을 더 많이 잡지만(검출률↑) 정상품 오검출이 늘어 재검사량↑
  - 판정 임계값을 높이면 → 재검사량↓ 이지만 유출(미검출) 불량↑

※ 아래 공정 조건은 실제 화신/완성차 라인 값이 아니라 '가상 시뮬레이션 조건'이다.
   UT 검사시간, 차체당 용접점 수, 택트타임, 비용비율은 사용자가 앱에서 바꿀 수 있다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .metrics import evaluate


@dataclass
class ProcessParams:
    ut_sec_per_weld: float = 15.0      # 용접점 1개 초음파 검사 시간 [s] (가상, 휴대형 A-scan 가정)
    welds_per_body: int = 130          # 차체 1대당 대상 용접점 수 (본 데이터 완전차체 평균 ≈ 130)
    takt_sec: float = 60.0             # 라인 택트타임 [s/대] (가상)
    cost_ratio_fn_fp: float = 50.0     # 불량 유출 1건 비용 / 오검출 재검사 1건 비용 (가상)
    fault_rate: float = 0.04           # 공정 불량률 가정 (본 데이터 전체 79/1,965 ≈ 4.0%)


def simulate(y, score, thr, p: ProcessParams = ProcessParams()) -> dict:
    """주어진 임계값에서 품질·검사량·생산성 지표를 계산한다.

    검출률(recall)·오검출률(FAR)은 평가 데이터에서 측정하고, 1,000대 환산은 '가정 공정 불량률'로 한다.
      재검사 비율 = 불량률 × 검출률 + (1 - 불량률) × 오검출률
    (평가셋의 불량 비율을 그대로 쓰면 샘플링 방식에 따라 환산값이 왜곡되기 때문)
    """
    e = evaluate(y, score, thr)
    fault_rate = p.fault_rate
    flag_rate = fault_rate * e["recall"] + (1 - fault_rate) * e["false_alarm_rate"]  # 재검사 대상 비율
    welds_1000 = 1000 * p.welds_per_body               # 차체 1,000대 생산 시 용접점 수
    ut_hours = welds_1000 * flag_rate * p.ut_sec_per_weld / 3600
    full_ut_hours = welds_1000 * p.ut_sec_per_weld / 3600
    # 라인 속도를 맞추기 위해 필요한 검사원 수 = (대당 재검사 시간) / 택트
    inspectors = flag_rate * p.welds_per_body * p.ut_sec_per_weld / p.takt_sec
    return {
        **e,
        "flag_rate_eval": e["n_flagged"] / e["n"],     # 평가셋에서 실제 재검사 대상 비율
        "flag_rate": flag_rate,
        "extra_ut_per_1000_bodies": welds_1000 * flag_rate,
        "ut_hours_per_1000_bodies": ut_hours,
        "ut_time_saving_vs_full": 1 - ut_hours / full_ut_hours,   # 전수 UT 대비 검사시간 절감률
        "inspectors_needed": inspectors,
        "escaped_per_1000_bodies": welds_1000 * fault_rate * e["miss_rate"],
        "caught_per_1000_bodies": welds_1000 * fault_rate * e["recall"],
        "relative_cost": e["fp"] + p.cost_ratio_fn_fp * e["fn"],  # 오검출 1건 = 1 단위
    }


def sweep(y, score, p: ProcessParams = ProcessParams(), n_points: int = 200) -> pd.DataFrame:
    """임계값을 바꿔가며 trade-off 곡선을 만든다."""
    qs = np.unique(np.quantile(score, np.linspace(0, 1, n_points)))
    return pd.DataFrame([simulate(y, score, t, p) for t in qs])


def recommend(y, score, p: ProcessParams = ProcessParams(), min_recall: float | None = None) -> dict:
    """검증(OOF) 데이터 기준 권장 임계값.
    - min_recall 지정: 검출률 조건을 만족하는 임계값 중 재검사량 최소
    - 미지정: 가상 비용함수(오검출 + 비용비 × 유출) 최소
    """
    df = sweep(y, score, p, n_points=400)
    if min_recall is not None:
        ok = df[df["recall"] >= min_recall]
        row = ok.sort_values(["n_flagged", "threshold"], ascending=[True, False]).iloc[0]
    else:
        row = df.sort_values(["relative_cost", "threshold"], ascending=[True, False]).iloc[0]
    return row.to_dict()


def main():
    """결과 파일 생성: 판정 기준별 품질·생산성 비교표 (OOF로 기준 결정 → 테스트에 적용)."""
    from . import config as C
    pr = pd.read_csv(C.RESULT_DIR / "predictions.csv")
    p = ProcessParams()
    rows = []
    # 정책표는 모델 × 특징 세트(full / no_length) 별로 만든다 → 앱에서 선택한 조합과 판정이 일치
    for fs, model in [(fs, m) for fs in ["full", "no_length"] for m in ["RandomForest", "XGBoost", "LogReg", "Rule"]]:
        sub = pr[(pr.model == model) & (pr.feature_set == fs)]
        oof, te = sub[sub.split == "dev_oof"], sub[sub.split == "test"]
        policies = {
            "F1 최대": None, "비용 최소(FN=50×FP)": "cost",
            "검출률 ≥ 70%": 0.7, "검출률 ≥ 90%": 0.9,
        }
        for pname, pol in policies.items():
            if pol is None:
                from .metrics import best_f1_threshold
                thr = best_f1_threshold(oof.fault.values, oof.score.values)
            elif pol == "cost":
                thr = recommend(oof.fault.values, oof.score.values, p)["threshold"]
            else:
                thr = recommend(oof.fault.values, oof.score.values, p, min_recall=pol)["threshold"]
            r_oof = simulate(oof.fault.values, oof.score.values, thr, p)
            r_te = simulate(te.fault.values, te.score.values, thr, p)
            rows.append({"model": model, "feature_set": fs, "policy": pname, "threshold": thr,
                         **{f"oof_{k}": r_oof[k] for k in ["recall", "false_alarm_rate", "flag_rate"]},
                         **{f"test_{k}": r_te[k] for k in [
                             "recall", "false_alarm_rate", "precision", "tp", "fp", "fn", "n_flagged", "flag_rate",
                             "ut_time_saving_vs_full", "inspectors_needed", "escaped_per_1000_bodies",
                             "relative_cost"]}})
        # 전체 곡선 저장 (테스트셋, 그래프용 — 보고서 그림은 full 기준)
        if fs == "full":
            sw = sweep(te.fault.values, te.score.values, p)
            sw.assign(model=model).to_csv(C.RESULT_DIR / f"tradeoff_test_{model}.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULT_DIR / "inspection_policies.csv", index=False, encoding="utf-8-sig")
    with open(C.RESULT_DIR / "process_params.json", "w", encoding="utf-8") as f:
        import json
        json.dump({**asdict(p), "note": "가상 시뮬레이션 조건 (실제 라인 값 아님)"}, f, ensure_ascii=False, indent=2)
    pd.set_option("display.width", 250)
    print(out[["model", "feature_set", "policy", "threshold", "oof_recall", "test_recall", "test_false_alarm_rate",
               "test_tp", "test_fp", "test_fn", "test_ut_time_saving_vs_full", "test_inspectors_needed"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
