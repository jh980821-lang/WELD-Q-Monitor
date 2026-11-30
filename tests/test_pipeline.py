"""검증 테스트:  python -m pytest -q

1) 신호처리 함수가 손계산과 일치하는지
2) 데이터 누출이 없는지 (차체 분리, 기준파형 LOO)
3) 평가지표·공정 시뮬레이션 수식이 맞는지
4) 저장된 모델이 재현 가능한 결과를 내는지
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.data_loader import WeldData, effective_length, phase_bounds  # noqa: E402
from src.features import SpotReference, static_features  # noqa: E402
from src.inspection import ProcessParams, simulate  # noqa: E402
from src.metrics import evaluate, threshold_for_recall  # noqa: E402

HAS_DATA = (C.RAW_DIR / "labels.csv").exists()
HAS_MODEL = (C.MODEL_DIR / "weldq_models.joblib").exists()


def synthetic(n=6, L=300, seed=0):
    """예열 50스텝 + 휴지 10스텝 + 본용접 240스텝의 가상 파형."""
    rng = np.random.default_rng(seed)
    V = np.zeros((n, 1000), np.float32)
    I = np.zeros((n, 1000), np.float32)
    F = np.zeros((n, 1000), np.float32)
    V[:, :50], V[:, 60:L] = 0.4, 0.5 + 0.01 * rng.standard_normal((n, L - 60))
    I[:, :50], I[:, 60:L] = 0.5, 0.7 + 0.01 * rng.standard_normal((n, L - 60))
    F[:, :L] = 0.3
    meta = pd.DataFrame({"car_body": np.arange(n) // 2, "spot": [1] * n, "fault": [0] * (n - 1) + [1],
                         "length": L, "force_length": L, "force_missing": 0, "p1_end": 50, "p2_start": 60})
    return WeldData(meta, {"voltage": V, "current": I, "force": F})


def test_effective_length_and_phase():
    d = synthetic()
    assert (effective_length(d.signals["voltage"]) == 300).all()
    assert phase_bounds(d.signals["voltage"][0], 300) == (50, 60)
    assert phase_bounds(np.ones(100), 100) == (0, 0)  # 휴지 구간 없으면 단일 통전


def test_static_features_values():
    d = synthetic()
    st = static_features(d)
    seg = d.signals["current"][0][60:300]
    assert st.loc[0, "i2_rms"] == pytest.approx(np.sqrt(np.mean(seg.astype(float) ** 2)), rel=1e-5)
    assert st.loc[0, "p1_duration"] == 50 and st.loc[0, "p2_duration"] == 240
    assert st.loc[0, "f_std"] == pytest.approx(0.0, abs=1e-7)


def test_vi_corr_is_affine_invariant():
    """정규화(양의 아핀 변환)를 해도 상관계수는 그대로 → 정규화 데이터에서도 물리적 의미 유지."""
    d = synthetic()
    c1 = static_features(d)["vi_corr"].to_numpy()
    d.signals["voltage"] = np.where(d.signals["voltage"] != 0, d.signals["voltage"] * 1.7 + 0.1, 0)
    c2 = static_features(d)["vi_corr"].to_numpy()
    np.testing.assert_allclose(c1, c2, atol=1e-4)


def test_spot_reference_leave_one_out():
    """학습 샘플은 자기 자신을 뺀 기준파형과 비교해야 한다 (자기 자신 포함 시 편차가 과소평가)."""
    d = synthetic()
    ref = SpotReference().fit(d)
    loo = ref.transform(d, is_train=True)["v_ref_rmse"]
    no_loo = ref.transform(d, is_train=False)["v_ref_rmse"]
    normal = d.meta.fault == 0
    assert (loo[normal] > no_loo[normal]).all()
    # 기준파형은 정상 샘플만으로 만들어진다
    expected = d.signals["voltage"][normal.to_numpy()].astype(float).mean(0)
    np.testing.assert_allclose(ref.reference("voltage", 1, 300), expected, rtol=1e-6)


def test_evaluate_counts():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([.1, .6, .2, .9, .3])
    e = evaluate(y, s, 0.5)
    assert (e["tp"], e["fp"], e["fn"], e["tn"]) == (1, 1, 1, 2)
    assert e["false_alarm_rate"] == pytest.approx(1 / 3)
    assert e["miss_rate"] == pytest.approx(0.5)
    assert threshold_for_recall(y, s, 1.0) == pytest.approx(0.3)


def test_simulate_formula():
    y = np.array([0] * 90 + [1] * 10)
    s = np.r_[np.zeros(81), np.ones(9), np.ones(8), np.zeros(2)]  # FAR 0.1, recall 0.8
    p = ProcessParams(ut_sec_per_weld=10, welds_per_body=100, takt_sec=50, fault_rate=0.05)
    r = simulate(y, s, 0.5, p)
    flag = 0.05 * 0.8 + 0.95 * 0.1
    assert r["flag_rate"] == pytest.approx(flag)
    assert r["inspectors_needed"] == pytest.approx(flag * 100 * 10 / 50)
    assert r["escaped_per_1000_bodies"] == pytest.approx(1000 * 100 * 0.05 * 0.2)


@pytest.mark.skipif(not HAS_DATA, reason="원본 데이터 없음 (python -m src.data_loader 로 다운로드)")
def test_dataset_facts_and_split():
    from src.data_loader import build_dataset, load_raw
    meta, sig = load_raw()
    assert len(meta) == 1976 and meta.fault.sum() == 79
    assert meta.car_body.nunique() == 28 and meta.spot.nunique() == 158
    assert all(v.shape == (1976, 1000) for v in sig.values())
    d = build_dataset()
    dev_b = set(d.meta.loc[d.meta.split == "dev", "car_body"])
    test_b = set(d.meta.loc[d.meta.split == "test", "car_body"])
    assert dev_b.isdisjoint(test_b), "학습/평가에 같은 차체가 있으면 데이터 누출"
    assert d.meta.fault.sum() == 79  # 중복 제거 시 불량 샘플은 잃지 않음


def test_download_raw_rejects_corrupted_file(tmp_path, monkeypatch):
    """로컬 파일의 SHA256 이 고정 커밋 값과 다르면 재사용하지 않고 오류를 낸다 (네트워크 불필요)."""
    from src import data_loader
    monkeypatch.setattr(C, "RAW_DIR", tmp_path)
    monkeypatch.setattr(C, "RAW_FILES", ["labels.csv"])
    (tmp_path / "labels.csv").write_text("Car Body,Welding Spot,Date,Fault\n0,0,2023-06-13,1\n")
    with pytest.raises(ValueError, match="SHA256"):
        data_loader.download_raw()


def test_download_failure_is_converted_only_at_network_boundary(tmp_path, monkeypatch):
    """원본이 없을 때 URLError(모의)는 RawDownloadError(파일명·재시도 안내)로, 무관한 예외는 그대로 전파."""
    import urllib.error
    from src import data_loader
    from src.data_loader import RawDownloadError, RawIntegrityError
    monkeypatch.setattr(C, "RAW_DIR", tmp_path)

    def offline(url, *a, **k):
        raise urllib.error.URLError("모의 오프라인")
    monkeypatch.setattr("urllib.request.urlretrieve", offline)
    with pytest.raises(RawDownloadError) as ei:
        data_loader.download_raw()
    assert ei.value.filename == "labels.csv" and "재시도" in str(ei.value)
    assert not isinstance(ei.value, RawIntegrityError)
    assert not list(tmp_path.glob("*.part"))

    # 스트림 도중 TLS 오류: 일부를 .part 에 쓴 뒤 실패해도 RawDownloadError 로 바뀌고 .part 는 지워진다
    import ssl

    def tls_drop(url, filename, *a, **k):
        Path(filename).write_bytes(b"partial")
        raise ssl.SSLError("모의 TLS 오류")
    monkeypatch.setattr("urllib.request.urlretrieve", tls_drop)
    with pytest.raises(RawDownloadError):
        data_loader.download_raw()
    assert not list(tmp_path.glob("*.part"))

    # 무관한 예외는 그대로 전파하되, 쓰다 만 .part 는 남기지 않는다
    def bug(url, filename, *a, **k):
        Path(filename).write_bytes(b"partial")
        raise KeyError("unrelated")
    monkeypatch.setattr("urllib.request.urlretrieve", bug)
    with pytest.raises(KeyError):
        data_loader.download_raw()
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.skipif(not HAS_DATA, reason="원본 데이터 없음")
def test_raw_files_match_pinned_commit_and_split_has_no_shared_waveforms():
    from src.data_loader import build_dataset, cross_split_duplicates, download_raw, sha256_of
    assert all(sha256_of(C.RAW_DIR / f) == C.RAW_SHA256[f] for f in C.RAW_FILES)
    assert set(download_raw().values()) == {"reused"}      # 있으면 다운로드하지 않음
    d = build_dataset()
    assert len(cross_split_duplicates(d)) == 0, "dev/test 양쪽에 같은 파형이 있으면 누출"
    # 검사 함수가 실제로 누출을 잡아내는지: test 샘플 하나를 dev 로 복제해 넣는다
    k = int(np.where(d.meta.split == "test")[0][0])
    fake = WeldData(pd.concat([d.meta, d.meta.iloc[[k]].assign(split="dev")], ignore_index=True),
                    {s: np.vstack([v, v[[k]]]) for s, v in d.signals.items()})
    assert len(cross_split_duplicates(fake)) == 2


@pytest.mark.skipif(not HAS_DATA, reason="원본 데이터 없음")
def test_cv_folds_have_disjoint_car_bodies():
    from sklearn.model_selection import StratifiedGroupKFold
    from src.data_loader import build_dataset
    d = build_dataset()
    dev = d.meta[d.meta.split == "dev"]
    cv = StratifiedGroupKFold(C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)
    for tr, va in cv.split(dev, dev.fault, dev.car_body):
        assert set(dev.car_body.iloc[tr]).isdisjoint(dev.car_body.iloc[va])
        assert dev.fault.iloc[va].sum() > 0


@pytest.mark.skipif(not (HAS_DATA and HAS_MODEL), reason="학습된 모델 없음 (python -m src.train)")
def test_policy_table_follows_feature_set_and_matches_judgment():
    """정책표(검출률≥70%)가 특징 세트별로 있고, 그 임계값으로 앱 엔진이 실제 판정한 결과와 일치하는지."""
    from src.inference import WeldQEngine
    pol = pd.read_csv(C.RESULT_DIR / "inspection_policies.csv")
    eng = WeldQEngine()
    expected = {"full": (0.059923, 20, 77, 4), "no_length": (0.065930, 18, 64, 6)}
    y = eng.test.meta.fault.to_numpy()
    for fs, (thr_ref, tp, fp, fn) in expected.items():
        r = pol[(pol.model == "RandomForest") & (pol.feature_set == fs) & (pol.policy == "검출률 ≥ 70%")].iloc[0]
        assert r.threshold == pytest.approx(thr_ref, abs=1e-6)
        assert (r.test_tp, r.test_fp, r.test_fn) == (tp, fp, fn)
        flag = eng.scores("RandomForest", fs) >= r.threshold
        assert (int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())) == (tp, fp, fn)


@pytest.mark.skipif(not HAS_DATA, reason="원본 데이터 없음")
def test_spot_history_baseline_reference_values():
    from src.baseline_spot import expected_detections, spot_history_scores
    from src.data_loader import build_dataset
    from sklearn.metrics import average_precision_score
    m = build_dataset().meta
    dev, test = m[m.split == "dev"].reset_index(drop=True), m[m.split == "test"].reset_index(drop=True)
    oof, ts = spot_history_scores(dev, test)
    assert average_precision_score(dev.fault, oof) == pytest.approx(0.2743, abs=5e-5)
    assert average_precision_score(test.fault, ts) == pytest.approx(0.5100, abs=5e-5)
    e = expected_detections(test.fault.to_numpy(), ts, 97)
    assert e["expected_detected"] == pytest.approx(19.16, abs=0.005)
    assert (e["n_above_cut"], e["faults_above_cut"], e["tie_size"], e["tie_faults"]) == (87, 19, 310, 5)
    assert 97 * test.fault.mean() == pytest.approx(5.86, abs=0.005)


@pytest.mark.skipif(not (HAS_DATA and HAS_MODEL), reason="학습된 모델 없음 (python -m src.train)")
def test_saved_model_reproduces_results():
    from src.inference import WeldQEngine
    eng = WeldQEngine()
    pr = pd.read_csv(C.RESULT_DIR / "predictions.csv")
    ref = pr[(pr.split == "test") & (pr.model == "RandomForest") & (pr.feature_set == "full")].set_index("row_id")
    s = pd.Series(eng.scores("RandomForest"), index=eng.test.meta.row_id)
    np.testing.assert_allclose(s.loc[ref.index].to_numpy(), ref.score.to_numpy(), atol=1e-9)
