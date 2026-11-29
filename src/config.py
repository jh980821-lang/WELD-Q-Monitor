"""프로젝트 공통 설정 (경로, 난수 시드, 데이터 분할 기준).

모든 스크립트가 이 파일의 값을 공유하므로, 실험 조건을 바꿀 때는 여기만 수정한다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"

DATASET_URL = "https://github.com/smartdatapolito/resistance_spot_welding_dataset"
RAW_FILES = ["labels.csv", "voltage.csv", "current.csv", "force.csv"]

# 재현성: 원본은 고정 커밋에서 받고 SHA256 으로 무결성을 검증한다 (2026-11-29 확인 값)
DATASET_COMMIT = "cae57b522dd7b923d592ea7ff7e8092baa362416"
RAW_BASE_URL = ("https://raw.githubusercontent.com/smartdatapolito/"
                f"resistance_spot_welding_dataset/{DATASET_COMMIT}/")
RAW_SHA256 = {
    "labels.csv": "5f0dc537ac9aceffd6fc1be2b90d68fd2d481c59738097390bb9778b39331007",
    "voltage.csv": "7237a046a98b35d041309d3623d909fba153cf5b60a27ace9673af88a6a055e3",
    "current.csv": "0d01cda0b4f5bd280aaeff5676376dda491f78b09b29a651318ce7bd6b1b49c2",
    "force.csv": "7fb4db697401fcbe6c7710889e52fef322978d8646ba21627d6e68a5a071cba4",
}

SEED = 42           # 재현성을 위한 고정 난수 시드
N_STEPS = 1000      # 원본 시계열은 1,000 스텝으로 zero-padding 되어 있음
SIGNALS = ["voltage", "current", "force"]

# 시간 기반 홀드아웃: 이 날짜 이후 생산된 차체는 '미래 생산분'으로 보고 최종 평가에만 사용.
# (2024-02-21 이후 차체 24~27, 397개 용접 / 불량 24개)
TEST_START_DATE = "2024-02-21"

# 논문(Ciravegna et al., 2024)이 지적한 '불량 편중 용접 위치' (spot 84: 13/16, spot 73: 12/19 불량)
BIASED_SPOTS = [84, 73]

N_CV_FOLDS = 5      # 개발 데이터 내부의 차체 그룹 교차검증 폴드 수

for _d in (PROC_DIR, MODEL_DIR, RESULT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
