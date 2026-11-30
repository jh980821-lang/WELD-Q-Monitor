# WELD-Q Monitor
### Python·AI 기반 자동차 저항 점용접 불량 검출 및 검사 공정 최적화

실제 자동차 생산라인에서 수집된 **저항 점용접(RSW) 전압·전류·가압력 시계열**(공개 데이터셋)로
불량 판정 모델을 만들고, **판정 기준(임계값)에 따른 검출률·오검출률·초음파 재검사량·검사 인원**을
시뮬레이션해 생산기술 관점의 검사 기준을 제안하는 프로젝트입니다.

> ⚠️ 모니터링 화면은 공개 데이터를 **순차 재생**하는 방식이며 실제 설비와 연결된 실시간 데이터가 아닙니다.
> 공정 조건(UT 검사시간, 택트, 비용비)은 **가상 시뮬레이션 조건**입니다.

![WELD-Q Monitor 화면](docs/portfolio/img/app_monitor.png)

📄 **[포트폴리오 PDF (6장)](docs/portfolio/WELD-Q_portfolio.pdf)** · [기술보고서](docs/01_technical_report.md)

---

## 1. 핵심 결과 (재현 가능, seed=42)

| 평가 | 모델 | PR-AUC | 검출률(Recall) | 정밀도 | 정상 오검출률 | 혼동행렬 TP/FP/FN/TN |
|---|---|---|---|---|---|---|
| 개발셋 차체그룹 5-fold OOF | Random Forest | 0.333 | 0.455 | 0.455 | 2.0% | 25/30/30/1483 |
| **시간순 홀드아웃 테스트** (불량 24) | **Random Forest** | **0.503** (95% 구간 0.29~0.71, 용접점 단위 부트스트랩·시험 차체 4대) | **0.50** | **0.60** | **2.1%** | 12/8/12/365 |
| 시간순 홀드아웃 테스트 | XGBoost | 0.490 | 0.50 | 0.44 | 4.0% | 12/15/12/358 |
| 시간순 홀드아웃 테스트 | Logistic Regression | 0.235 | 0.21 | 0.33 | 2.7% | 5/10/19/363 |
| 시간순 홀드아웃 테스트 | 기준값(골든파형 편차) | 0.049 | 0.00 | – | 0.0% | 0/0/24/373 |
| 테스트 − 불량 편중 spot 84·73 제외 | Random Forest | 0.278 | 0.35 | 0.43 | 2.1% | 6/8/11/365 |

- 무작위 판정의 PR-AUC 기준선 = 불량 비율(테스트 0.060). 정확도는 '모두 정상' 판정만으로도 94%이므로 사용하지 않음.
- 위 표의 임계값은 OOF F1 최대 기준이라 기준값 모델은 판정을 거의 내지 않습니다(TP=FP=0). **같은 운영 조건으로 공정하게 비교**하려고,
  모든 모델에 OOF '검출률 ≥ 70%' 임계값을 적용한 테스트 결과도 산출했습니다 (`results/metrics_test_recall70.csv`):

| 모델 (OOF 검출률 ≥ 70% 기준) | 임계값 | 테스트 검출률 | 정상 오검출률 | TP/FP/FN/TN |
|---|---|---|---|---|
| **Random Forest** | 0.060 | **83.3%** | **20.6%** | 20/77/4/296 |
| XGBoost | 0.053 | 79.2% | 20.6% | 19/77/5/296 |
| Logistic Regression | 0.427 | 70.8% | 35.1% | 17/131/7/242 |
| 기준값(골든파형 편차) | 1.018 | 66.7% | 62.7% | 16/234/8/139 |

  → 기준값 모델도 검출률을 비슷하게 맞추면 불량을 잡기는 하지만, 정상 오검출이 RF의 약 3배(234 vs 77건)라 재검사 부담이 큽니다.
- **검사 기준 제안**: OOF에서 '검출률 ≥ 70%' 조건으로 정한 임계값(RF 0.06)을 테스트에 적용하면
  용접점의 **24%(97점)만 초음파 재검사해서 불량의 83%(20/24)를 찾음** → **무작위 샘플링(기대 5.86건) 대비** 약 **3.4배**.
  (가상조건: 전수 UT 대비 검사시간 약 77% 절감)
- **위치 이력 비교 기준** (`results/baseline_spot_history.csv`): 파형 없이 *용접 위치별 과거 불량률*만으로 순위를 매겨도

| 방법 | OOF AP | 시험 AP | 같은 97점 검사 시 기대 검출 |
|---|---|---|---|
| 무작위 샘플링 | 0.035 | 0.060 | 5.86건 |
| 위치 이력 (위치별 과거 불량률) | 0.274 | **0.510** | 19.16건 |
| Random Forest (파형 특징) | **0.333** | 0.503 | **20건** |

  → 3.4배 효율의 대부분은 위치 이력만으로도 얻을 수 있고, **파형 특징의 추가 효과(약 0.8건)는 불확실**합니다.
- **'필요 검사원 7.5명'의 의미**: 가상 조건(130점/대 중 AI 표시 약 23%, UT 15초/점, 60초 택트)에서의 **작업량 환산**이며 현장 실적이 아닙니다.
  적용 방안으로는 기존 샘플링 인력(예: 1~2명)의 가용 시간 안에서 위험 점수 상위부터 배정하는 방식을 제안하지만,
  그 효과는 검증되지 않았습니다. 3.4배는 홀드아웃에서 97점을 재검사했을 때의 측정값입니다.
- **한계 (그대로 보고)**: 성능은 제한적이며, 편중 spot을 빼면 PR-AUC가 0.28로 떨어진다.
  → AI가 초음파 검사를 **대체**할 수준은 아니고, **재검사 대상의 우선순위를 정하는 보조 도구**로 쓰는 것이 타당하다.
  원 논문(Ciravegna et al., 2024)의 결론과 같은 방향.

## 2. 실행 방법 (Windows, GPU 불필요)

**원클릭 실행**: 설치(아래 첫 두 줄)만 하면 프로젝트 폴더의 `run_monitor.cmd`를 더블클릭해 WELD-Q Monitor를 열 수 있습니다.
첫 실행 때 원본 CSV(약 72MB)를 고정 커밋에서 자동으로 받아 SHA256을 검증하고 전처리 캐시를 만들므로 1~2분 걸립니다.
두 번째부터는 다운로드 없이 전처리 캐시를 재사용하지만, **앱을 시작할 때마다 원본 CSV 4개의 SHA256을 다시 검증**합니다.
원본이 손상되거나 바뀌었으면 캐시가 있어도 해당 파일명을 표시하고 판정을 중단합니다(슬라이더 조작 때는 다시 검사하지 않음).
원본이 없는데 오프라인이라 내려받지 못하면, 대상 파일명과 재시도 방법(인터넷 연결 후 재실행 또는 수동으로 data/raw에 복사)을 안내하고 판정을 중단합니다.
이미 실행 중이면 브라우저만 엽니다 (포트 8510).
학습된 모델은 저장소에 포함되어 있어 ①~⑤를 실행하지 않아도 앱이 동작합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data_loader      # ① 데이터 다운로드(고정 커밋 + SHA256 검증) + 정제 + 분할 누출 점검
.\.venv\Scripts\python.exe -m src.train            # ② 특징 추출·학습·검증 (약 3~5분)
.\.venv\Scripts\python.exe -m src.inspection       # ③ 검사 기준별 공정 시뮬레이션
.\.venv\Scripts\python.exe -m src.report_figures   # ④ 분석 그래프 생성
.\.venv\Scripts\python.exe -m pytest -q tests      # ⑤ 검증 테스트 (21개)
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.port 8510   # ⑥ WELD-Q Monitor → http://localhost:8510
```
(8510 포트를 쓰는 이유: 이 PC에서는 8501 포트를 다른 프로그램이 쓰고 있어 화면이 섞일 수 있음)

## 3. 확장성과 전공 연결

- **왜 점용접 데이터인가**: 공개된 실제 완성차 양산 데이터 중 **초음파 검사 정답 라벨**까지 갖춘 용접 데이터이기 때문입니다.
- **섀시 아크(CO2) 용접으로의 확장**: `신호 동기화 → 유효 구간 정의 → 차체(제품) 그룹 평가 → 미검출·검사 부하 trade-off 분석`
  파이프라인을 그대로 재사용하고, 유효 구간을 **아크 온·오프 구간**으로 다시 정의한 뒤 **현장 비드 검사 결과를 라벨로 재학습**합니다.
  (특징은 단락 주기·아크 전압 변동 등 공정에 맞게 재설계 필요)
- **전자공학 전공 연결**: 아날로그 회로 파형 측정·노이즈 분석(LDO PSRR 16dB 개선)과 하드웨어 시험절차서 작성 경험을
  용접 파형 **구간 분리**, 입력 데이터 **무결성 검증**(고정 커밋·SHA256·분할 누출 점검), **판정 기준 문서화**에 적용했습니다.

## 4. 폴더 구조

```
data/raw/           원본 CSV (자동 다운로드, CC BY-NC 4.0)
data/processed/     정제 데이터·특징 캐시
src/config.py       경로·시드·분할 기준
src/data_loader.py  다운로드, 중복 제거, 유효 길이·예열/본용접 구간 검출
src/features.py     전자공학 기반 특징 + spot 정상 기준파형(골든 파형) 편차
src/models.py       기준값 판정 / 로지스틱 회귀 / 랜덤포레스트 / XGBoost
src/metrics.py      Precision·Recall·F1·PR-AUC·오검출률·미검출률·부트스트랩 CI
src/train.py        차체 그룹 교차검증 + 시간순 홀드아웃 평가, 모델 저장
src/inspection.py   임계값별 재검사량·검사시간·검사원·유출불량 시뮬레이션 (모델×특징 세트별 정책표)
src/baseline_spot.py  위치 이력(위치별 과거 불량률) 비교 기준
src/report_figures.py  EDA·결과 그래프
src/inference.py    저장 모델 추론 엔진 (앱·테스트 공용)
app/app.py          Streamlit 검사 프로그램 WELD-Q Monitor
tests/              검증 코드 (신호처리 수식, 데이터 누출, 지표, 재현성)
models/             학습된 모델 번들 (weldq_models.joblib)
results/            지표 CSV, 예측값, 특징 중요도, figures/
docs/               기술보고서, 포트폴리오 요약, 면접 Q&A, 코드 설명서
run_monitor.cmd     WELD-Q Monitor 원클릭 실행 (Windows)
```

## 5. 문서
- [기술보고서](docs/01_technical_report.md)
- [포트폴리오 요약](docs/02_portfolio_summary.md) · [제출용 6장 PDF](docs/portfolio/WELD-Q_portfolio.pdf) (원본 HTML: docs/portfolio/portfolio.html)
- [면접 예상 질문과 답변](docs/03_interview_QA.md)
- [초보자용 코드·기술 설명서](docs/04_code_guide.md)

## 6. 데이터 출처·라이선스
- 데이터: [smartdatapolito/resistance_spot_welding_dataset](https://github.com/smartdatapolito/resistance_spot_welding_dataset) — CC BY-NC 4.0 (비상업적 이용), 커밋 `cae57b5` 고정
- 논문: G. Ciravegna, F. Galante, D. Giordano, T. Cerquitelli, M. Mellia,
  "Fault Prediction in Resistance Spot Welding: A Comparison of Machine Learning Approaches," *Electronics* 13(18), 3693, 2024. doi:10.3390/electronics13183693
- 이 저장소의 코드는 논문 코드를 복제하지 않고 독립적으로 작성했습니다 (차이점은 기술보고서 2장).
- 코드 라이선스: [MIT](LICENSE). 데이터는 위 원저작자의 CC BY-NC 4.0을 따르며 이 저장소에 포함하지 않습니다.
