"""Streamlit 앱 스모크 테스트: 화면 전체가 예외 없이 그려지는지 확인."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_MODEL = (ROOT / "models" / "weldq_models.joblib").exists()


@pytest.mark.skipif(not HAS_MODEL, reason="학습된 모델 없음 (python -m src.train)")
def test_app_renders_without_exception():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any("WELD-Q Monitor" in t.value for t in at.title)
    # 다음 버튼 → 재생 위치 증가
    pos = at.session_state["pos"]
    next(b for b in at.button if "다음" in b.label).click().run()
    assert not at.exception
    assert at.session_state["pos"] == pos + 1
