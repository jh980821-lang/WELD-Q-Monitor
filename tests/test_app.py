"""Streamlit 앱 스모크·회귀 테스트."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_MODEL = (ROOT / "models" / "weldq_models.joblib").exists()


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.skipif(not HAS_MODEL, reason="학습된 모델 없음 (python -m src.train)")
def test_app_renders_without_exception():
    at = _app()
    assert any("WELD-Q Monitor" in t.value for t in at.title)
    pos = at.session_state["pos"]
    next(b for b in at.button if "다음" in b.label).click().run()
    assert not at.exception
    assert at.session_state["pos"] == pos + 1


@pytest.mark.skipif(not HAS_MODEL, reason="학습된 모델 없음 (python -m src.train)")
def test_app_stops_on_corrupted_raw_even_with_cache(tmp_path, monkeypatch):
    """전처리 캐시가 있어도 원본 해시가 다르면 앱이 파일명을 표시하고 판정을 중단하는지 (네트워크 불필요)."""
    import shutil
    from src import config as C
    from streamlit.testing.v1 import AppTest
    raw = tmp_path / "raw"
    raw.mkdir()
    for f in C.RAW_FILES:
        shutil.copy(C.RAW_DIR / f, raw / f)
    (raw / "labels.csv").write_bytes((raw / "labels.csv").read_bytes() + b"\n")   # 1바이트 손상
    assert (C.PROC_DIR / "clean.npz").exists()          # 캐시는 있는 상태
    monkeypatch.setattr(C, "RAW_DIR", raw)
    import streamlit as st
    st.cache_resource.clear()      # 새 앱 프로세스 시작과 같은 상태 (같은 pytest 프로세스의 앞선 테스트 캐시 제거)
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception
    assert any("labels.csv" in e.value and "SHA256" in e.value for e in at.error)
    assert len(at.sidebar.slider) == 0                   # 판정 화면이 그려지지 않음
    st.cache_resource.clear()      # 뒤 테스트가 손상 상태의 영향을 받지 않게


@pytest.mark.skipif(not HAS_MODEL, reason="학습된 모델 없음 (python -m src.train)")
def test_app_rule_default_and_feature_set_switch():
    """Rule 기본 임계값이 OOF 값 그대로(잘림 없이) 쓰이고, 특징 세트를 바꾸면 그 세트의 기준이 적용되는지."""
    from src.inference import WeldQEngine
    eng = WeldQEngine()
    at = _app()
    # 1) Rule: 기본값 = OOF F1 최대 임계값(≈12.0, 시험 점수 최댓값 6.27보다 큼) → 시험 TP=FP=0
    at.sidebar.selectbox[0].set_value("Rule").run()
    assert not at.exception
    thr_rule = eng.default_threshold("Rule", "full")
    assert thr_rule > float(eng.scores("Rule", "full").max())
    assert at.sidebar.slider[0].value == pytest.approx(thr_rule, abs=1e-9)
    assert int((eng.scores("Rule", "full") >= at.sidebar.slider[0].value).sum()) == 0
    # 2) no_length + RandomForest: 슬라이더 기본값이 no_length 모델의 OOF 기준으로 바뀐다
    at.sidebar.radio[0].set_value("no_length").run()
    at.sidebar.selectbox[0].set_value("RandomForest").run()
    assert not at.exception
    assert at.sidebar.slider[0].value == pytest.approx(eng.default_threshold("RandomForest", "no_length"), abs=1e-9)
