"""Streamlit 앱 스모크·회귀 테스트."""
import hashlib
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_MODEL = (ROOT / "models" / "weldq_models.joblib").exists()


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


def _write_synthetic_raw(raw: Path) -> dict[str, str]:
    """원본과 같은 형식의 작은 CSV 4개(6점)를 만들고 SHA256 을 돌려준다 (실제 원본·네트워크 불필요)."""
    keys = pd.DataFrame({"Car Body": [0, 0, 1, 1, 2, 2], "Welding Spot": [0, 1, 0, 1, 0, 1],
                         "Date": ["2023-06-13"] * 4 + ["2024-03-13"] * 2})
    keys.assign(Fault=[0, 0, 0, 1, 0, 0]).to_csv(raw / "labels.csv", index=False)
    t = np.arange(1000)
    wave = np.where(t < 50, 0.4, np.where(t < 60, 0.0, np.where(t < 400, 0.5, 0.0)))
    for name, scale in (("voltage", 1.0), ("current", 1.2), ("force", 0.6)):
        cols = {f"{name.capitalize()} T-{i}": np.round(wave[i] * scale * (1 + 0.01 * np.arange(6)), 6)
                for i in range(1000)}
        pd.concat([keys, pd.DataFrame(cols)], axis=1).to_csv(raw / f"{name}.csv", index=False)
    return {f: hashlib.sha256((raw / f).read_bytes()).hexdigest()
            for f in ("labels.csv", "voltage.csv", "current.csv", "force.csv")}


@pytest.fixture
def isolated_data(tmp_path, monkeypatch):
    """임시 raw/processed 로 전역 경로·기대 해시를 바꾸고, Streamlit 캐시를 앞뒤로 비운다 (끝나면 모두 복원)."""
    import streamlit as st
    from src import config as C
    raw, proc = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    proc.mkdir()
    monkeypatch.setattr(C, "RAW_DIR", raw)
    monkeypatch.setattr(C, "PROC_DIR", proc)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield raw, proc
    st.cache_resource.clear()     # 이 테스트에서 만든 (손상·실패) 상태가 뒤 테스트로 새지 않게
    st.cache_data.clear()
    # monkeypatch 가 RAW_DIR / PROC_DIR / RAW_SHA256 / urlretrieve 를 원래 값으로 되돌린다


@pytest.fixture
def raw_http_server(tmp_path, monkeypatch):
    """원본 CSV 를 내려주는 임시 로컬 HTTP 서버. state["mode"] 로 응답을 바꾼다.
    - "ok"        : 200 + Content-Length 로 파일 전체
    - "503"       : 503 Service Unavailable
    - "truncated" : 200 + Transfer-Encoding: chunked 로 앞부분만 보내고 종료 청크(0\\r\\n\\r\\n) 전에 연결을 끊음
    """
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    src = tmp_path / "server_files"
    src.mkdir()
    hashes = _write_synthetic_raw(src)
    state = {"mode": "ok", "hits": []}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            name = self.path.rsplit("/", 1)[-1]
            state["hits"].append(name)
            body = (src / name).read_bytes()
            if state["mode"] == "503":
                msg = b"maintenance"
                self.send_response(503)
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
            elif state["mode"] == "truncated":
                part = body[: len(body) // 2]
                self.send_response(200)
                self.send_header("Content-Type", "text/csv")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")   # 청크 1개만
                self.wfile.flush()
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)                  # 종료 청크 없이 끊음
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/csv")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")   # 시스템 프록시를 거치지 않게
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/", hashes, state
    srv.shutdown()
    srv.server_close()


def _run_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    at.run()
    return at


@pytest.mark.skipif(not HAS_MODEL, reason="학습된 모델 없음 (python -m src.train)")
def test_app_renders_without_exception():
    at = _app()
    assert any("WELD-Q Monitor" in t.value for t in at.title)
    pos = at.session_state["pos"]
    next(b for b in at.button if "다음" in b.label).click().run()
    assert not at.exception
    assert at.session_state["pos"] == pos + 1


def test_app_stops_on_corrupted_raw_even_with_cache(isolated_data, monkeypatch):
    """전처리 캐시가 있어도 원본 1바이트가 손상되면 파일명을 표시하고 판정을 중단한다.
    로컬 data/raw·clean.npz·앞선 테스트·네트워크에 의존하지 않는다 (단독 실행 가능)."""
    from src import config as C
    from src.data_loader import build_dataset
    raw, proc = isolated_data
    monkeypatch.setattr(C, "RAW_SHA256", _write_synthetic_raw(raw))   # 정상 원본과 기대 해시
    build_dataset(use_cache=False)                                     # 정상 원본으로 캐시 생성
    assert (proc / "clean.npz").exists() and (proc / "clean_meta.csv").exists()

    p = raw / "labels.csv"                                             # 1바이트 손상 (크기 동일)
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0x01
    p.write_bytes(bytes(b))

    at = _run_app()
    assert not at.exception
    msgs = [e.value for e in at.error]
    assert any("labels.csv" in m and "SHA256" in m and "무결성" in m for m in msgs), msgs
    assert len(at.sidebar.slider) == 0                                 # 판정 화면이 그려지지 않음


def test_app_stops_with_retry_guide_when_download_fails(isolated_data, monkeypatch):
    """원본이 없고 다운로드가 실패(URLError, 모의)하면 대상 파일명과 재시도 방법을 안내하고 판정을 중단한다."""
    calls = []

    def offline(url, *a, **k):
        calls.append(url)
        raise urllib.error.URLError("모의 오프라인")
    monkeypatch.setattr("urllib.request.urlretrieve", offline)
    at = _run_app()
    assert not at.exception
    msgs = [e.value for e in at.error]
    assert any("labels.csv" in m and "다운로드" in m and "재시도" in m for m in msgs), msgs
    assert not any("SHA256" in m or "무결성" in m for m in msgs)       # 해시 불일치 안내와 구분
    assert len(at.sidebar.slider) == 0
    assert len(calls) == 1 and calls[0].endswith("labels.csv")        # 첫 파일에서 바로 중단
    assert not list(isolated_data[0].glob("*.part"))                   # 임시 파일 정리


@pytest.mark.parametrize("mode", ["503", "truncated"])
def test_app_real_http_failure_then_retry_succeeds(isolated_data, raw_http_server, monkeypatch, mode):
    """실제 로컬 HTTP 서버로 503 / chunked 중간 끊김을 재현한다 (모킹 아님).
    파일명·재시도 안내를 보이고 판정을 멈추며(미처리 예외 없음) .part 가 남지 않아야 하고,
    서버가 정상화되면 같은 폴더에서 다시 받아 검증까지 통과해야 한다."""
    from src import config as C
    from src.data_loader import build_dataset, download_raw, sha256_of
    raw, _ = isolated_data
    base, hashes, state = raw_http_server
    monkeypatch.setattr(C, "RAW_BASE_URL", base)
    monkeypatch.setattr(C, "RAW_SHA256", hashes)

    state["mode"] = mode
    at = _run_app()
    assert not at.exception, at.exception                              # IncompleteRead 등으로 크래시하지 않음
    msgs = [e.value for e in at.error]
    assert any("labels.csv" in m and "다운로드" in m and "재시도" in m for m in msgs), msgs
    if mode == "503":
        assert any("503" in m for m in msgs), msgs                     # 상태 코드도 표시
    assert not any("SHA256" in m or "무결성" in m for m in msgs)
    assert len(at.sidebar.slider) == 0                                 # 판정 화면 없음
    assert state["hits"] == ["labels.csv"]                             # 첫 파일에서 중단
    assert not list(raw.glob("*.part")) and not (raw / "labels.csv").exists()

    state["mode"] = "ok"                                               # 서버 정상화 → 같은 폴더에서 재시도
    assert download_raw() == {f: "downloaded" for f in C.RAW_FILES}
    assert all(sha256_of(raw / f) == hashes[f] for f in C.RAW_FILES)
    assert not list(raw.glob("*.part"))
    assert download_raw() == {f: "reused" for f in C.RAW_FILES}
    assert len(build_dataset(use_cache=False).meta) == 6


def test_app_does_not_mask_unrelated_errors(isolated_data, monkeypatch):
    """다운로드 경계 밖의 무관한 예외는 무결성·다운로드 안내로 바꾸지 않고 그대로 드러난다."""
    def broken(url, *a, **k):
        raise KeyError("unexpected bug")
    monkeypatch.setattr("urllib.request.urlretrieve", broken)
    at = _run_app()
    assert at.exception                                                # 예외가 그대로 보인다
    assert not any("무결성" in e.value or "다운로드" in e.value for e in at.error)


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
