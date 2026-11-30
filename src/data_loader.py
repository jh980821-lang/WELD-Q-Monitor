"""원본 데이터 다운로드·로드·정제.

원본 구조 (직접 확인한 사실):
- labels.csv  : Car Body, Welding Spot, Date, Fault(1=불량)
- voltage/current/force.csv : 앞 3열은 동일한 키, 이후 'X T-0' ~ 'X T-999' 1,000 스텝
- 모든 시계열은 변수별로 [0,1] 정규화 + 1,000 스텝까지 zero-padding (README 명시)
  → 물리 단위(V, kA, kN)가 아니므로 전압/전류 = 저항, V*I = 전력처럼 해석하면 안 된다.
"""
from __future__ import annotations

import hashlib
import http.client
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


class RawDataError(Exception):
    """원본 데이터 준비 실패의 공통 부모 (앱은 이 두 하위 예외만 안내 화면으로 처리)."""


class RawIntegrityError(RawDataError, ValueError):
    """원본 CSV 의 SHA256 이 고정 커밋 값과 다름 (손상·다른 버전)."""


class RawDownloadError(RawDataError, RuntimeError):
    """원본 CSV 가 없고 고정 커밋에서 내려받지 못함 (오프라인·URLError 등)."""

    def __init__(self, filename: str, url: str, reason: str):
        self.filename, self.url, self.reason = filename, url, reason
        super().__init__(
            f"{filename}: 원본 다운로드 실패 ({reason}).\n"
            f"재시도 방법: 인터넷 연결을 확인한 뒤 앱(또는 `python -m src.data_loader`)을 다시 실행하세요. "
            f"오프라인이라면 {url} 의 파일을 다른 PC에서 받아 {C.RAW_DIR} 에 같은 이름으로 넣으면 됩니다.")


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# 다운로드 경계에서만 RawDownloadError 로 바꾸는 예외 (KeyError 등 무관한 예외는 그대로 전파)
#  - URLError(HTTPError·ContentTooShortError 포함), 타임아웃, 연결 끊김
#  - http.client.HTTPException: chunked 전송이 종료 청크 전에 끊기면 IncompleteRead 가 난다
#  - ssl.SSLError: 스트림 도중 TLS 오류 (OSError 하위지만 위 항목에는 포함되지 않음)
_DOWNLOAD_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError,
                    http.client.HTTPException, ssl.SSLError)


def _download_reason(e: BaseException) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code} {e.reason}"            # 상태 코드도 함께 표시 (예: HTTP 503 Service Unavailable)
    if isinstance(e, urllib.error.URLError):
        return str(e.reason)
    return f"{type(e).__name__}: {e}"                 # 예: IncompleteRead: IncompleteRead(71 bytes read)


def download_raw(force: bool = False) -> dict[str, str]:
    """원본 CSV 4개를 준비하고 SHA256 으로 무결성을 검증한다.

    - 로컬에 있으면 다운로드 없이 해시만 확인해 재사용
    - 없으면(또는 force) 고정 커밋(config.DATASET_COMMIT)의 raw URL 에서 받아 검증 후 저장
    - 해시가 다르면 RawIntegrityError (다른 버전·손상된 파일로 실험하는 것을 막기 위함)
    - 내려받지 못하면 RawDownloadError (네트워크 오류만 이 경계에서 변환, 그 밖의 예외는 그대로 전파)
    반환: {파일명: "reused" | "downloaded"}
    """
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for f in C.RAW_FILES:
        dst = C.RAW_DIR / f
        expected = C.RAW_SHA256[f]
        if dst.exists() and not force:
            got = sha256_of(dst)
            if got != expected:
                raise RawIntegrityError(f"{f}: SHA256 불일치 (로컬 {got[:12]}… / 기대 {expected[:12]}…). "
                                        "파일을 지우고 다시 실행하면 고정 커밋에서 새로 받습니다.")
            status[f] = "reused"
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        url = C.RAW_BASE_URL + f
        print(f"downloading {f} (commit {C.DATASET_COMMIT[:7]}) ...")
        try:
            try:   # 다운로드 경계: 네트워크·HTTP·TLS 계열 오류만 RawDownloadError 로 바꾼다
                urllib.request.urlretrieve(url, tmp)
            except _DOWNLOAD_ERRORS as e:
                raise RawDownloadError(f, url, _download_reason(e)) from e
            got = sha256_of(tmp)
            if got != expected:
                raise RawIntegrityError(f"{f}: 다운로드 파일 SHA256 불일치 ({got[:12]}…)")
            tmp.replace(dst)
        finally:   # replace 까지 끝나지 않은 모든 경로(무관한 예외 포함)에서 쓰다 만 .part 를 지운다
            tmp.unlink(missing_ok=True)
        status[f] = "downloaded"
    return status


def cross_split_duplicates(data: "WeldData") -> pd.DataFrame:
    """dev 와 test 양쪽에 '3채널 파형이 완전히 같은' 샘플이 있는지 찾는다.

    같은 파형이 학습과 평가에 동시에 들어가면 모델이 답을 외워 성능이 부풀려진다.
    반환: 양쪽에 걸친 중복 행 (없으면 빈 DataFrame)
    """
    stacked = np.ascontiguousarray(np.concatenate([data.signals[k] for k in C.SIGNALS], axis=1))
    digests = np.array([hashlib.sha1(row.tobytes()).hexdigest() for row in stacked])
    m = data.meta.assign(_h=digests)
    both = m.groupby("_h")["split"].nunique()
    leak = m[m["_h"].isin(both[both > 1].index)]
    return leak.drop(columns="_h")


@dataclass
class WeldData:
    meta: pd.DataFrame            # 한 행 = 용접 1점 (car_body, spot, date, fault, 길이 정보 등)
    signals: dict[str, np.ndarray]  # 'voltage' / 'current' / 'force' -> (N, 1000)

    @property
    def y(self) -> np.ndarray:
        return self.meta["fault"].to_numpy()

    def subset(self, mask) -> "WeldData":
        mask = np.asarray(mask)
        return WeldData(self.meta[mask].reset_index(drop=True),
                        {k: v[mask] for k, v in self.signals.items()})


def effective_length(x: np.ndarray) -> np.ndarray:
    """zero-padding 을 제외한 실제 신호 길이 = 마지막 0이 아닌 값의 위치 + 1."""
    nz = x != 0
    return np.where(nz.any(1), x.shape[1] - np.argmax(nz[:, ::-1], axis=1), 0)


def phase_bounds(v: np.ndarray, length: int) -> tuple[int, int]:
    """전압 파형에서 '예열(1단계) / 휴지 / 본 용접(2단계)' 경계를 찾는다.

    반환: (p1_end, p2_start). 1단계 = [0, p1_end), 2단계 = [p2_start, length).
    휴지 구간(0 값)이 없으면 단일 통전으로 보고 (0, 0) 을 반환한다.
    """
    seg = v[:length]
    zeros = np.where(seg == 0)[0]
    if len(zeros) == 0 or zeros[0] == 0:
        return 0, 0
    p1_end = int(zeros[0])
    after = np.where(seg[p1_end:] != 0)[0]
    if len(after) == 0:
        return 0, 0
    return p1_end, int(p1_end + after[0])


def load_raw() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    # 새 설치(원본 없음)에서도 앱·학습이 바로 동작하도록: 없으면 고정 커밋에서 받고, 있으면 해시만 검증
    download_raw()
    lab = pd.read_csv(C.RAW_DIR / "labels.csv")
    sig = {}
    for name in C.SIGNALS:
        df = pd.read_csv(C.RAW_DIR / f"{name}.csv")
        if not (df.iloc[:, :2].to_numpy() == lab.iloc[:, :2].to_numpy()).all():
            raise ValueError(f"{name}.csv 의 키 순서가 labels.csv 와 다릅니다")
        sig[name] = df.iloc[:, 3:].to_numpy(dtype=np.float32)
    meta = lab.rename(columns={"Car Body": "car_body", "Welding Spot": "spot",
                               "Date": "date", "Fault": "fault"})
    meta["date"] = pd.to_datetime(meta["date"])
    return meta, sig


def build_dataset(drop_exact_duplicates: bool = True, use_cache: bool = True) -> WeldData:
    """정제된 데이터셋을 만든다. 결과는 data/processed/clean.npz 에 캐시.

    캐시가 있어도 먼저 원본 CSV 4개의 SHA256 을 검증한다(정상 원본이면 네트워크 요청 없음).
    원본이 바뀌었거나 손상되면 ValueError 로 중단해, 검증되지 않은 원본에서 만든 캐시로 판정하지 않게 한다.
    """
    download_raw()
    cache = C.PROC_DIR / "clean.npz"
    meta_cache = C.PROC_DIR / "clean_meta.csv"
    if use_cache and cache.exists() and meta_cache.exists():
        z = np.load(cache)
        meta = pd.read_csv(meta_cache, parse_dates=["date"])
        return WeldData(meta, {k: z[k] for k in C.SIGNALS})

    meta, sig = load_raw()
    meta["row_id"] = np.arange(len(meta))  # 원본 CSV 행 번호 (추적용)

    # 1) 완전 중복(같은 차체·위치 + 세 신호가 모두 동일) 제거 → 평가 시 같은 샘플이 두 번 세어지는 것 방지
    stacked = np.concatenate([sig[k] for k in C.SIGNALS], axis=1)
    key = meta[["car_body", "spot"]].astype(str).agg("_".join, axis=1)
    sig_hash = pd.util.hash_array(np.ascontiguousarray(stacked).view(np.uint8).reshape(len(meta), -1)
                                  .sum(axis=1).astype(np.int64))  # 빠른 1차 필터
    dup_mask = np.zeros(len(meta), dtype=bool)
    if drop_exact_duplicates:
        for _, idx in meta.groupby(key).groups.items():
            idx = list(idx)
            for i in range(1, len(idx)):
                for j in range(i):
                    if sig_hash[idx[i]] == sig_hash[idx[j]] and np.array_equal(stacked[idx[i]], stacked[idx[j]]):
                        dup_mask[idx[i]] = True
                        break
    meta["exact_duplicate_removed"] = dup_mask.sum()

    # 2) 길이·단계 정보
    meta["length"] = effective_length(sig["voltage"])
    meta["force_length"] = effective_length(sig["force"])
    meta["force_missing"] = (sig["force"].max(axis=1) == 0).astype(int)
    bounds = [phase_bounds(v, L) for v, L in zip(sig["voltage"], meta["length"])]
    meta["p1_end"] = [b[0] for b in bounds]
    meta["p2_start"] = [b[1] for b in bounds]

    keep = ~dup_mask
    meta = meta[keep].reset_index(drop=True)
    sig = {k: v[keep] for k, v in sig.items()}
    meta["split"] = np.where(meta["date"] >= pd.Timestamp(C.TEST_START_DATE), "test", "dev")

    np.savez_compressed(cache, **sig)
    meta.to_csv(meta_cache, index=False)
    return WeldData(meta, sig)


def data_quality_report(meta_raw: pd.DataFrame, sig_raw: dict[str, np.ndarray]) -> dict:
    """결측·이상 여부 점검 결과를 dict 로 반환 (EDA 스크립트에서 사용)."""
    rep = {"n_rows": len(meta_raw)}
    for k, x in sig_raw.items():
        rep[f"{k}_nan"] = int(np.isnan(x).sum())
        rep[f"{k}_min"] = float(x.min())
        rep[f"{k}_max"] = float(x.max())
        rep[f"{k}_all_zero_rows"] = int((x.max(axis=1) == 0).sum())
    rep["duplicate_keys"] = int(meta_raw.duplicated(subset=["car_body", "spot"]).sum())
    rep["n_car_bodies"] = int(meta_raw["car_body"].nunique())
    rep["n_spots"] = int(meta_raw["spot"].nunique())
    rep["n_fault"] = int(meta_raw["fault"].sum())
    rep["n_normal"] = int((meta_raw["fault"] == 0).sum())
    rep["date_min"] = str(meta_raw["date"].min().date())
    rep["date_max"] = str(meta_raw["date"].max().date())
    return rep


if __name__ == "__main__":
    print("raw files:", download_raw())
    d = build_dataset(use_cache=False)
    m = d.meta
    print("dev/test cross-split identical waveforms:", len(cross_split_duplicates(d)))
    print(m.groupby("split")["fault"].agg(["count", "sum"]))
    print("removed exact duplicates:", int(m["exact_duplicate_removed"].iloc[0]))
    print("phase gap found:", (m["p2_start"] > 0).mean())
    print(m[["p1_end", "p2_start", "length"]].describe())
