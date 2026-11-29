"""모델 학습·검증 파이프라인.

데이터 분할 (데이터 누출 방지):
  ┌ dev  (2024-02-21 이전 차체, 1,568점) ─ 차체 단위 StratifiedGroupKFold(5)
  │        → Out-of-fold(OOF) 예측으로 모델 비교 + 판정 임계값 결정
  └ test (2024-02-21 이후 차체, 397점)   ─ 학습·임계값 결정에 전혀 쓰지 않고 마지막에 1회 평가
  같은 차체의 용접점은 같은 날 같은 설비 상태에서 만들어져 서로 닮았으므로,
  학습/평가에 같은 차체가 섞이면 성능이 과대평가된다 → 차체(group) 단위로 분리.
  spot 기준파형(SpotReference)도 각 fold 의 학습 데이터 정상 샘플로만 만든다.

실행:  python -m src.train
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .data_loader import build_dataset, cross_split_duplicates, download_raw
from .inspection import ProcessParams, recommend
from .features import SpotReference, feature_matrix, static_features
from .metrics import best_f1_threshold, bootstrap_ci, evaluate
from .models import make_models

FEATURE_SETS = {"full": False, "no_length": True}  # 이름 -> drop_length


def get_static(data) -> pd.DataFrame:
    path = C.PROC_DIR / "static_features.csv"
    if path.exists():
        st = pd.read_csv(path)
        if len(st) == len(data.meta):
            return st
    st = static_features(data)
    st.to_csv(path, index=False)
    return st


def run_oof(dev, st_dev, drop_length: bool):
    """개발 데이터에서 차체 그룹 교차검증 → 모델별 OOF 점수."""
    y = dev.y
    groups = dev.meta["car_body"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)
    oof = {name: np.zeros(len(y)) for name in make_models(1.0)}
    fold_id = np.zeros(len(y), dtype=int)
    fold_scores = []
    for f, (tr, va) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        d_tr, d_va = dev.subset(np.isin(np.arange(len(y)), tr)), dev.subset(np.isin(np.arange(len(y)), va))
        ref = SpotReference().fit(d_tr)
        X_tr = feature_matrix(d_tr, st_dev.iloc[tr], ref, is_train=True, drop_length=drop_length)
        X_va = feature_matrix(d_va, st_dev.iloc[va], ref, is_train=False, drop_length=drop_length)
        pw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
        fold_id[va] = f
        for name, model in make_models(pw).items():
            model.fit(X_tr, y[tr])
            oof[name][va] = model.predict_proba(X_va)[:, 1]
            e = evaluate(y[va], oof[name][va], 0.5)
            fold_scores.append({"fold": f, "model": name, "pr_auc": e["pr_auc"],
                                "n_fault": int(y[va].sum()), "n": len(va)})
    return oof, fold_id, pd.DataFrame(fold_scores)


def main():
    download_raw()
    data = build_dataset()
    leak = cross_split_duplicates(data)
    if len(leak):
        raise ValueError(f"dev/test 양쪽에 동일한 3채널 파형 {len(leak)}건 — 분할 누출")
    st = get_static(data)
    is_dev = (data.meta["split"] == "dev").to_numpy()
    dev, test = data.subset(is_dev), data.subset(~is_dev)
    st_dev, st_test = st[is_dev].reset_index(drop=True), st[~is_dev].reset_index(drop=True)
    biased_test = test.meta["spot"].isin(C.BIASED_SPOTS).to_numpy()

    rows_oof, rows_test, preds, fold_tables, importances = [], [], [], [], []
    rows_r70 = []  # 동일 운영 조건 비교: OOF '검출률 ≥ 70%' 임계값을 모든 모델에 적용
    bundles = {}
    for fs_name, drop_len in FEATURE_SETS.items():
        print(f"\n### feature set: {fs_name}")
        oof, fold_id, fold_df = run_oof(dev, st_dev, drop_len)
        fold_df["feature_set"] = fs_name
        fold_tables.append(fold_df)

        # 최종 모델: 개발 데이터 전체로 학습
        ref = SpotReference().fit(dev)
        X_dev = feature_matrix(dev, st_dev, ref, is_train=True, drop_length=drop_len)
        X_test = feature_matrix(test, st_test, ref, is_train=False, drop_length=drop_len)
        pw = (dev.y == 0).sum() / dev.y.sum()
        for name, model in make_models(pw).items():
            thr = best_f1_threshold(dev.y, oof[name])          # 임계값은 OOF 로만 결정
            e_oof = evaluate(dev.y, oof[name], thr)
            e_oof.update(model=name, feature_set=fs_name)
            pr_folds = fold_df[fold_df.model == name]["pr_auc"]
            e_oof["pr_auc_fold_mean"], e_oof["pr_auc_fold_std"] = pr_folds.mean(), pr_folds.std()
            rows_oof.append(e_oof)

            model.fit(X_dev, dev.y)
            s_test = model.predict_proba(X_test)[:, 1]
            e_t = evaluate(test.y, s_test, thr)
            ci = bootstrap_ci(test.y, s_test, thr, seed=C.SEED)
            e_t.update(model=name, feature_set=fs_name, subset="test_all",
                       **{f"{k}_ci95": f"{lo:.2f}~{hi:.2f}" for k, (lo, hi) in ci.items()})
            rows_test.append(e_t)
            e_nb = evaluate(test.y[~biased_test], s_test[~biased_test], thr)
            e_nb.update(model=name, feature_set=fs_name, subset="test_excl_biased_spots")
            rows_test.append(e_nb)
            # 공정 비교: F1 최대 기준만 보면 기준값 모델은 판정을 거의 내지 않아(TP=FP=0) 불공정하므로,
            # inspection.py 의 정책과 같은 방법(OOF 검출률 ≥ 70%, 재검사량 최소)으로 정한 임계값도 평가
            thr70 = float(recommend(dev.y, oof[name], ProcessParams(), min_recall=0.7)["threshold"])
            for subset, mask in (("test_all", np.ones(len(test.y), bool)), ("test_excl_biased_spots", ~biased_test)):
                e70 = evaluate(test.y[mask], s_test[mask], thr70)
                e70.update(model=name, feature_set=fs_name, subset=subset, policy="OOF recall>=0.7",
                           oof_recall=evaluate(dev.y, oof[name], thr70)["recall"])
                rows_r70.append(e70)
            print(f"{name:12s} OOF PR-AUC {e_oof['pr_auc']:.3f} F1 {e_oof['f1']:.3f} | "
                  f"TEST PR-AUC {e_t['pr_auc']:.3f} R {e_t['recall']:.2f} P {e_t['precision']:.2f} "
                  f"FAR {e_t['false_alarm_rate']:.3f} | excl.biased PR-AUC {e_nb['pr_auc']:.3f}")

            preds.append(pd.DataFrame({
                "row_id": dev.meta["row_id"], "car_body": dev.meta["car_body"], "spot": dev.meta["spot"],
                "split": "dev_oof", "fold": fold_id, "fault": dev.y, "score": oof[name],
                "model": name, "feature_set": fs_name}))
            preds.append(pd.DataFrame({
                "row_id": test.meta["row_id"], "car_body": test.meta["car_body"], "spot": test.meta["spot"],
                "split": "test", "fold": -1, "fault": test.y, "score": s_test,
                "model": name, "feature_set": fs_name}))

            # 특징 중요도 (테스트셋 순열 중요도, PR-AUC 기준)
            if name in ("LogReg", "RandomForest", "XGBoost"):
                pi = permutation_importance(model, X_test, test.y, scoring="average_precision",
                                            n_repeats=20, random_state=C.SEED, n_jobs=-1)
                imp = pd.DataFrame({"feature": X_test.columns, "perm_mean": pi.importances_mean,
                                    "perm_std": pi.importances_std, "model": name, "feature_set": fs_name})
                if name == "RandomForest":
                    imp["impurity"] = model[-1].feature_importances_
                if name == "LogReg":
                    imp["coef"] = model[-1].coef_[0]
                importances.append(imp)

            bundles[(fs_name, name)] = {"model": model, "threshold": thr,
                                        "features": list(X_dev.columns)}
        bundles[(fs_name, "_ref")] = ref

    m_oof, m_test = pd.DataFrame(rows_oof), pd.DataFrame(rows_test)
    m_oof.to_csv(C.RESULT_DIR / "metrics_dev_oof.csv", index=False)
    m_test.to_csv(C.RESULT_DIR / "metrics_test.csv", index=False)
    pd.DataFrame(rows_r70).to_csv(C.RESULT_DIR / "metrics_test_recall70.csv", index=False)
    pd.concat(preds).to_csv(C.RESULT_DIR / "predictions.csv", index=False)
    pd.concat(fold_tables).to_csv(C.RESULT_DIR / "cv_fold_scores.csv", index=False)
    pd.concat(importances).to_csv(C.RESULT_DIR / "feature_importance.csv", index=False)

    # 앱/재현용 모델 번들 저장
    joblib.dump({"bundles": bundles, "feature_sets": FEATURE_SETS,
                 "test_start_date": C.TEST_START_DATE, "seed": C.SEED},
                C.MODEL_DIR / "weldq_models.joblib")
    X_test_full = feature_matrix(test, st_test, bundles[("full", "_ref")], is_train=False)
    X_test_full.assign(row_id=test.meta["row_id"].to_numpy()).to_csv(C.PROC_DIR / "test_features.csv", index=False)
    with open(C.RESULT_DIR / "run_info.json", "w", encoding="utf-8") as fp:
        json.dump({"n_dev": int(len(dev.y)), "n_dev_fault": int(dev.y.sum()),
                   "n_test": int(len(test.y)), "n_test_fault": int(test.y.sum()),
                   "n_test_biased_spot_faults": int(test.y[biased_test].sum()),
                   "cv": f"StratifiedGroupKFold({C.N_CV_FOLDS}) by car_body", "seed": C.SEED,
                   "dataset_commit": C.DATASET_COMMIT, "cross_split_identical_waveforms": int(len(leak))},
                  fp, ensure_ascii=False, indent=2)
    print("\nsaved results to", C.RESULT_DIR)
    # 비교 기준: 위치별 과거 불량률만 쓴 순위 (결과: results/baseline_spot_history.csv)
    from .baseline_spot import main as spot_baseline
    print("\n### baseline: spot history vs RF (same inspection budget)")
    spot_baseline()


if __name__ == "__main__":
    main()
