# 초보자용 코드·기술 설명서

Python 기초 문법(변수, 함수, for문, 리스트·딕셔너리)만 알면 따라올 수 있도록 썼습니다.

---

## 1. 전체 흐름 한눈에 보기

```
[GitHub CSV] ─download_raw─▶ data/raw
      │
      ▼  build_dataset()            src/data_loader.py
[정제 데이터]  중복 제거 · 유효 길이 · 예열/본용접 경계 · dev/test 구분
      │
      ▼  static_features()          src/features.py
[샘플별 특징]  RMS, 기울기, 변화량, V-I 상관, 가압력 편차 …
      │
      ▼  SpotReference.fit/transform
[기준파형 편차]  위치별 정상 평균 파형과 비교 (학습 데이터만, LOO)
      │
      ▼  run_oof() / main()         src/train.py
[모델 학습·검증]  차체 그룹 5-fold → 임계값 → 시간순 테스트
      │
      ├─▶ results/*.csv, models/weldq_models.joblib
      ▼  simulate() / sweep()       src/inspection.py
[공정 시뮬레이션]  재검사량, UT 시간, 검사원, 유출 불량
      │
      ▼  app/app.py (Streamlit)
[WELD-Q Monitor]
```

## 2. 사용 라이브러리

| 라이브러리 | 역할 | 이 프로젝트에서 쓰는 곳 |
|---|---|---|
| NumPy | 숫자 배열 계산 | 파형 (N×1000 배열) 연산 |
| Pandas | 표(DataFrame) 처리 | 라벨·특징·결과 표 |
| SciPy | 통계 검정 | Mann–Whitney U (단일 특징 판별력) |
| scikit-learn | 머신러닝 | 로지스틱 회귀, 랜덤포레스트, 교차검증, 지표 |
| XGBoost | 부스팅 모델 | 추가 비교 모델 |
| Matplotlib / Plotly | 그래프 | 보고서 그림 / 앱의 대화형 그래프 |
| Streamlit | 웹 화면 | 검사 프로그램 |
| openpyxl | Excel 저장 | 검사 결과 내보내기 |
| joblib | 모델 저장 | 학습된 모델 파일 |
| pytest | 테스트 | 수식·누출·재현성 검증 |

## 3. 파일별 핵심 함수

### 3.1 `src/data_loader.py`

**`effective_length(x)`** — zero-padding을 뺀 실제 길이
```python
nz = x != 0                                  # 0이 아닌 위치 True
last = x.shape[1] - np.argmax(nz[:, ::-1], 1)  # 뒤집어서 처음 True가 나오는 위치 → 마지막 비영(非零) 위치
```
배열을 뒤집은 뒤 `argmax`로 첫 True를 찾는 방법입니다. for문 없이 1,965개를 한 번에 계산합니다.

**`phase_bounds(v, length)`** — 예열/본용접 경계
전압이 처음으로 0이 되는 지점이 예열 끝(`p1_end`)이고, 그 뒤 다시 0이 아닌 값이 나오는 지점이 본 용접 시작(`p2_start`)입니다.

**`build_dataset()`** — 정제
1. 같은 (차체, 위치) 쌍 중 세 신호가 완전히 같은 행은 삭제합니다 (`np.array_equal`).
2. 길이, 구간 경계, 가압력 결측 여부를 계산해 `meta` 표에 추가합니다.
3. 날짜가 2024-02-21 이후면 `split="test"`, 아니면 `"dev"`로 표시합니다.
4. 결과를 `data/processed/`에 캐시해서 다음 실행을 빠르게 합니다.

### 3.2 `src/features.py`

**`_seg_stats(s, prefix)`** — 한 구간의 통계 특징

| 이름 | 수식 | 코드 |
|---|---|---|
| 평균 | x̄ = (1/n)Σxᵢ | `s.mean()` |
| RMS | √((1/n)Σxᵢ²) | `np.sqrt(np.mean(s**2))` |
| Peak | max xᵢ | `s.max()` |
| 표준편차 | √((1/n)Σ(xᵢ−x̄)²) | `s.std()` |
| 상승 기울기 | (1/10)Σ(xᵢ₊₁−xᵢ), 처음 10개 | `np.diff(s)[:10].mean()` |
| 하강 기울기 | 마지막 10개 차분 평균 | `np.diff(s)[-10:].mean()` |
| 추세 | 최소제곱 직선 x≈a·t+b 의 a | `np.polyfit(t, s, 1)[0]` |
| 변화량 | (1/n)Σ\|xᵢ₊₁−xᵢ\| | `np.abs(d).sum()/len(s)` |

**`vi_corr`** — 피어슨 상관계수 r = cov(V,I) / (σ_V·σ_I), 범위는 −1~1입니다.
V' = aV + b (a>0)처럼 정규화해도 r은 변하지 않습니다. 그래서 정규화된 데이터에서도 의미가 유지됩니다.

**`SpotReference`** — 골든 파형
- `fit`: 위치(spot)별로 정상 샘플 파형의 **합계와 개수**를 저장합니다 (평균 = 합계/개수).
- `reference(..., exclude=x)`: (합계 − x) / (개수 − 1) = **자기 자신을 뺀 평균 (LOO)**.
- `_deviation`: 현재 파형과 기준파형의 차이로 RMSE = √(mean((x−ref)²)), 최대편차 max|x−ref|, 상관계수를 계산합니다.
- `transform`: 편차비 = RMSE / (그 위치 정상 샘플들의 RMSE 중앙값). 1이면 평소 수준, 3이면 평소의 3배로 벗어났다는 뜻입니다.

> 합계를 저장하는 이유: 평균만 저장하면 LOO 계산을 할 수 없습니다. 합계와 개수가 있으면 샘플 하나를 빼는 계산이 덧셈 한 번으로 끝납니다.

### 3.3 `src/models.py`

**로지스틱 회귀**
p(불량) = 1 / (1 + e^−(w·x + b)). w·x는 특징의 가중합입니다. 학습은 교차엔트로피 손실을 최소화하고, L2 규제(C=0.1)로 가중치가 너무 커지지 않게 합니다. `StandardScaler`로 특징의 단위를 맞춘 뒤 학습합니다.

**랜덤포레스트**
① 데이터를 복원추출(부트스트랩)해서 트리 하나를 학습하고, ② 각 분기에서 특징 일부만 후보로 씁니다. ③ 이렇게 만든 트리 500개의 불량 확률을 평균합니다. 트리 하나는 과적합되기 쉽지만, 서로 다른 트리를 평균하면 분산이 줄어듭니다.
- `class_weight="balanced_subsample"`: 각 트리의 표본에서 불량 샘플 가중치를 (정상 수/불량 수)만큼 높입니다.
- `min_samples_leaf=2`: 잎 노드에 최소 2개 샘플 → 샘플 하나를 외우는 것을 막습니다.

**XGBoost**
트리를 순서대로 추가하면서, 새 트리가 이전 모델의 오차(그래디언트)를 줄이도록 학습합니다. `max_depth=3`인 얕은 트리, `learning_rate=0.05`로 천천히 학습합니다.

**기준값 판정 (`RuleModel`)**
점수 = max(전압 편차비, 전류 편차비). 학습할 것은 없고 임계값만 정합니다. 현장의 관리한계(UCL) 방식에 해당합니다.

### 3.4 `src/train.py`

```python
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for tr, va in cv.split(X, y, groups=car_body):
    ref = SpotReference().fit(train_fold)          # 학습 fold로만 기준파형 생성
    X_tr = feature_matrix(train_fold, ..., is_train=True)   # LOO 적용
    X_va = feature_matrix(valid_fold, ..., is_train=False)
    model.fit(X_tr, y_tr)
    oof[va] = model.predict_proba(X_va)[:, 1]      # 한 번도 학습에 안 쓴 데이터의 예측
```
- **Group**: 같은 차체는 한 fold에만 들어갑니다.
- **Stratified**: 각 fold의 불량 비율을 비슷하게 맞춥니다.
- **OOF(Out-Of-Fold)**: 모든 dev 샘플이 '자신이 학습에 쓰이지 않은 모델'로 한 번씩 예측받습니다. 이 예측으로 임계값을 정합니다.

이후 dev 전체로 다시 학습해서 test를 **한 번만** 예측합니다. `permutation_importance`는 특징 하나의 값을 무작위로 섞었을 때 PR-AUC가 얼마나 떨어지는지로 중요도를 잽니다.

### 3.5 `src/metrics.py`

혼동행렬 (양성 = 불량)

| | 정상 판정 | 불량 판정 |
|---|---|---|
| 실제 정상 | TN | **FP (오검출)** |
| 실제 불량 | **FN (미검출 = 유출)** | TP |

- Precision = TP/(TP+FP): 불량이라고 판정한 것 중 실제 불량 비율
- Recall(검출률) = TP/(TP+FN)
- F1 = 2PR/(P+R)
- 정상 오검출률 = FP/(FP+TN), 불량 미검출률 = FN/(FN+TP) = 1 − Recall
- PR-AUC(average precision) = Σ(Rₙ − Rₙ₋₁)·Pₙ
- `bootstrap_ci`: 테스트셋에서 복원추출을 1,000번 반복해 지표의 2.5~97.5% 범위를 구합니다.

### 3.6 `src/inspection.py`

```python
flag_rate = p * recall + (1 - p) * FAR         # 재검사 대상 비율
ut_hours  = 1000 * welds_per_body * flag_rate * t_ut / 3600
inspectors = flag_rate * welds_per_body * t_ut / takt
escaped   = 1000 * welds_per_body * p * (1 - recall)
cost      = FP + ratio * FN
```
`sweep`은 임계값을 200개 지점에서 바꿔 가며 위 값을 계산해 trade-off 곡선을 만듭니다. `recommend`는 검출률 조건을 만족하는 기준 중 재검사량이 가장 적은 것, 또는 비용이 가장 작은 것을 고릅니다.

### 3.7 `app/app.py` (Streamlit)
- Streamlit은 위젯을 조작할 때마다 스크립트를 위에서부터 다시 실행합니다. 무거운 작업(모델 로드, 특징 계산)은 `@st.cache_resource` / `@st.cache_data`로 한 번만 실행합니다.
- 재생 위치는 `st.session_state.pos`에 저장해서 새로고침해도 유지됩니다.
- 자동 재생은 `@st.fragment(run_every=1.0)`로 모니터링 영역만 1초마다 다시 그립니다.
- Excel 저장은 `pd.ExcelWriter(engine="openpyxl")`로 시트 3개를 메모리에 쓴 뒤 `st.download_button`으로 내려받습니다.

## 4. 자주 나오는 개념 정리

| 개념 | 한 줄 설명 |
|---|---|
| 데이터 누출(leakage) | 평가 데이터의 정보가 학습에 섞여 성능이 부풀려지는 것 |
| 과적합 | 학습 데이터는 잘 맞히지만 새 데이터는 못 맞히는 상태 |
| 불균형 데이터 | 한 클래스가 압도적으로 많은 데이터 (정상 96%) |
| 임계값(threshold) | 점수가 이 값 이상이면 불량으로 판정 |
| 교란 변수 | 특징과 결과 모두에 영향을 주는 숨은 변수 (예: 용접 위치 → 길이·불량률) |
| 아핀 변환 | y = ax + b 형태의 변환. min-max 정규화가 여기에 해당 |
| 줄열 | 전류가 저항을 흐를 때 나는 열, Q = I²Rt |
| 동저항 | 용접 중 시간에 따라 변하는 전극 사이 저항 R(t) = V(t)/I(t) |
| 날림(expulsion) | 과입열로 녹은 금속이 튀어나가는 현상 → 너깃 손상 |

## 5. 직접 해 볼 실습 (면접 준비용)
1. `src/config.py`의 `TEST_START_DATE`를 바꾸고 `python -m src.train`을 다시 실행해 결과 변화를 관찰합니다.
2. `src/models.py`에서 랜덤포레스트 `n_estimators`를 100으로 줄여 성능·속도 변화를 확인합니다.
3. 앱에서 UT 검사시간을 30초로 바꾸면 필요 검사원 수가 어떻게 변하는지 손으로 계산해 맞춰 봅니다.
4. `tests/test_pipeline.py`의 `test_evaluate_counts`를 읽고 혼동행렬을 손으로 계산해 봅니다.
