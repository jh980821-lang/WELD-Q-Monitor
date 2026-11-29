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
