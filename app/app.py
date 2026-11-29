"""WELD-Q Monitor : 저항 점용접 품질 모니터링 프로그램 (Streamlit)

실행:  streamlit run app/app.py
※ 공개 데이터셋(시간순 홀드아웃 테스트셋 397점)을 순차 재생하는 방식이며,
   실제 설비와 연결된 실시간 데이터가 아니다.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve

from src import config as C
from src.data_loader import RawDownloadError, RawIntegrityError
from src.features import describe_feature
from src.inference import WeldQEngine
from src.inspection import ProcessParams, simulate, sweep
from src.models import MODEL_KR

st.set_page_config(page_title="WELD-Q Monitor", page_icon="⚡", layout="wide")
OK, NG, REF = "#4C78A8", "#E45756", "#888888"
SIG_KR = {"voltage": "전압", "current": "전류", "force": "가압력"}


@st.cache_resource(show_spinner="모델과 데이터를 불러오는 중...")
def get_engine() -> WeldQEngine:
    return WeldQEngine()


@st.cache_data(show_spinner=False)
def get_scores(model: str, fs: str) -> np.ndarray:
    return get_engine().scores(model, fs)


@st.cache_data(show_spinner=False)
def normal_ranges(fs: str) -> pd.DataFrame:
    """개발 데이터 정상 샘플의 특징값 5~95% 범위 (현재 값과 비교용)."""
    e = get_engine()
    X = e.features(fs, "dev")
    Xn = X[e.dev.y == 0]
    return pd.DataFrame({"p5": Xn.quantile(.05), "p50": Xn.median(), "p95": Xn.quantile(.95)})


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(C.RESULT_DIR / name)


# 앱 프로세스가 시작될 때 한 번(cache_resource) 원본 SHA256 을 검증한다. 위젯 조작 때마다 다시 읽지 않는다.
# 원본 준비 실패 두 가지만 안내 화면으로 처리하고, 그 밖의 예외는 그대로 드러낸다.
try:
    eng = get_engine()
except RawIntegrityError as err:      # 원본 해시 불일치
    st.title("WELD-Q Monitor")
    st.error(f"원본 데이터 무결성 검증 실패로 판정을 중단합니다.\n\n{err}", icon="🛑")
    st.stop()
except RawDownloadError as err:       # 원본 없음 + 다운로드 실패 (오프라인 등)
    st.title("WELD-Q Monitor")
    st.error(f"원본 데이터를 내려받지 못해 판정을 중단합니다.\n\n대상 파일: {err.filename}\n\n{err}", icon="📡")
    st.stop()
meta = eng.test.meta
N = len(meta)

# ───────────────────────── 사이드바 ─────────────────────────
st.sidebar.title("⚡ WELD-Q Monitor")
st.sidebar.caption("저항 점용접 AI 품질 판정 · 검사공정 시뮬레이터")
fs = st.sidebar.radio("특징 세트", ["full", "no_length"],
                      format_func=lambda x: {"full": "전체 특징", "no_length": "통전 길이 제외"}[x],
                      horizontal=True)
model = st.sidebar.selectbox("판정 모델", eng.models(fs), index=eng.models(fs).index("RandomForest"),
                             format_func=lambda m: MODEL_KR[m])
scores = get_scores(model, fs)
thr_default = eng.default_threshold(model, fs)
lo, hi = float(np.min(scores)), float(np.max(scores))
# 기본값은 OOF 에서 정한 임계값 그대로(반올림·잘림 없이) 사용한다.
# 모델·특징 세트마다 위젯 key 를 달리해, 전환하면 그 조합의 기본값으로 초기화되게 한다.
if model == "Rule":
    rule_max = float(np.ceil(max(5.0, hi, thr_default) * 1.1))  # 테스트 최댓값보다 큰 OOF 기준도 선택 가능
    thr = st.sidebar.slider("불량 판정 기준 (기준편차비)", 0.0, rule_max, float(thr_default), 0.001,
                            format="%.3f", key=f"thr_{model}_{fs}")
else:
    thr = st.sidebar.slider("불량 판정 기준 (점수 임계값)", 0.0, 1.0, float(thr_default), 0.001,
                            format="%.3f", key=f"thr_{model}_{fs}",
                            help="점수 ≥ 기준이면 '불량 의심' → 초음파 재검사 대상")
st.sidebar.caption(f"검증(OOF) F1 최대 기준값: **{thr_default:.3f}**")

st.sidebar.subheader("가상 공정 조건")
pp = ProcessParams(
    ut_sec_per_weld=st.sidebar.number_input("UT 검사시간 [s/점]", 1.0, 300.0, ProcessParams.ut_sec_per_weld, 1.0),
    welds_per_body=st.sidebar.number_input("차체당 용접점 수", 10, 6000, ProcessParams.welds_per_body, 10),
    takt_sec=st.sidebar.number_input("택트타임 [s/대]", 10.0, 600.0, ProcessParams.takt_sec, 5.0),
    cost_ratio_fn_fp=st.sidebar.number_input("유출 1건 비용 / 재검사 1건 비용", 1.0, 1000.0,
                                             ProcessParams.cost_ratio_fn_fp, 5.0),
    fault_rate=st.sidebar.number_input("공정 불량률 가정 [%]", 0.01, 50.0, ProcessParams.fault_rate * 100, 0.1,
                                       help="1,000대 환산에 사용. 기본값 = 데이터셋 전체 불량률") / 100,
)
st.sidebar.warning("공정 조건은 실제 라인 값이 아닌 **가상 시뮬레이션 조건**입니다.", icon="⚠️")

pred = (scores >= thr).astype(int)

# ───────────────────────── 헤더 ─────────────────────────
st.title("WELD-Q Monitor")
st.info("공개 데이터셋(Politecnico di Torino, 자동차 차체 저항 점용접)의 **시간순 홀드아웃 397점을 순차 재생**합니다. "
        "실제 설비와 연결된 실시간 데이터가 아닙니다. 신호는 [0,1] 정규화 값으로 물리 단위(V, kA, kN)가 아닙니다.",
        icon="ℹ️")

tab_mon, tab_perf, tab_sim, tab_eda, tab_exp = st.tabs(
    ["📈 실시간 재생 모니터링", "🧪 모델 성능 비교", "🏭 검사 기준 · 생산성 시뮬레이션", "🔍 데이터 분석", "💾 결과 저장"])

# ───────────────────────── 1. 모니터링 ─────────────────────────
with tab_mon:
    if "pos" not in st.session_state:
        st.session_state.pos = 30
    c = st.columns([1, 1, 1, 1, 4])
    if c[0].button("⏮ 처음"):
        st.session_state.pos = 1
    if c[1].button("◀ 이전"):
        st.session_state.pos = max(1, st.session_state.pos - 1)
    if c[2].button("다음 ▶"):
        st.session_state.pos = min(N, st.session_state.pos + 1)
    if c[3].button("+1대 ⏭"):
        cur_body = meta.car_body.iloc[st.session_state.pos - 1]
        nxt = np.where((meta.car_body != cur_body).to_numpy() & (np.arange(N) >= st.session_state.pos))[0]
        st.session_state.pos = int(nxt[0]) + 1 if len(nxt) else N
    st.session_state.pos = c[4].slider("재생 위치 (검사 완료 수량)", 1, N, st.session_state.pos)
    auto = st.toggle("자동 재생 (1초 간격)", value=False)

    @st.fragment(run_every=1.0 if auto else None)
    def monitor():
        if auto:
            st.session_state.pos = min(N, st.session_state.pos + 1)
        pos = st.session_state.pos
        k = pos - 1
        done = slice(0, pos)
        y_done, p_done = meta.fault.to_numpy()[done], pred[done]
        r = meta.iloc[k]

        m = st.columns(6)
        m[0].metric("전체 검사 수량", f"{pos} / {N}")
        m[1].metric("정상 판정", int((p_done == 0).sum()))
        m[2].metric("불량 의심 판정", int(p_done.sum()))
        m[3].metric("판정 불량률", f"{p_done.mean():.1%}")
        m[4].metric("UT 확인 불량 (라벨)", int(y_done.sum()),
                    help="데이터셋의 초음파 검사 결과. 실제 라인에서는 재검사 후에만 알 수 있음")
        m[5].metric("AI 검출 / 미검출", f"{int(((p_done == 1) & (y_done == 1)).sum())} / "
                                          f"{int(((p_done == 0) & (y_done == 1)).sum())}")

        left, right = st.columns([3, 1.25])
        with left:
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                                subplot_titles=[f"{SIG_KR[s]} (정규화)" for s in SIG_KR])
            L = int(r.length)
            for i, s in enumerate(SIG_KR, start=1):
                x = eng.test.signals[s][k][:L + 5]
                ref = eng.reference_waveform(s, int(r.spot), L, fs)
                if ref is not None and not (s == "force" and r.force_missing):
                    fig.add_trace(go.Scatter(y=ref[:L + 5], name="정상 기준 파형", line=dict(color=REF, dash="dash"),
                                             showlegend=(i == 1)), row=i, col=1)
                fig.add_trace(go.Scatter(y=x, name="현재 파형", line=dict(color=NG if pred[k] else OK),
                                         showlegend=(i == 1)), row=i, col=1)
            fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=1.08), xaxis3_title="시간 [step]")
            st.plotly_chart(fig, width="stretch", key=f"wave_{k}")
        with right:
            verdict = "🔴 불량 의심 → UT 재검사" if pred[k] else "🟢 정상 → 통과"
            st.subheader(verdict)
            st.markdown(f"**차체** {r.car_body} · **용접 위치** {r.spot} · **생산일** {pd.Timestamp(r.date):%Y-%m-%d}")
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=float(scores[k]),
                number={"valueformat": ".3f"},
                gauge={"axis": {"range": [0, max(1.0, hi) if model == "Rule" else 1.0]},
                       "bar": {"color": NG if pred[k] else OK},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": thr}}))
            g.update_layout(height=200, margin=dict(l=20, r=20, t=30, b=0), title="판정 점수")
            st.plotly_chart(g, width="stretch", key=f"gauge_{k}")
            st.caption(f"UT 라벨(참고용): {'불량' if r.fault else '정상'}"
                       + ("  ·  가압력 신호 결측" if r.force_missing else ""))
            X = eng.features(fs, "test")
            rng = normal_ranges(fs)
            imp = load_csv("feature_importance.csv")
            top = (imp[(imp.model == "RandomForest") & (imp.feature_set == fs)]
                   .sort_values("perm_mean", ascending=False).feature.head(8).tolist())
            rows = []
            for f in top:
                v = X.iloc[k][f]
                lo5, hi95 = rng.loc[f, "p5"], rng.loc[f, "p95"]
                flag = "" if pd.isna(v) else ("▲" if v > hi95 else ("▼" if v < lo5 else ""))
                rows.append({"특징": describe_feature(f), "현재값": v, "정상범위(5~95%)": f"{lo5:.3g} ~ {hi95:.3g}",
                             "": flag})
            st.markdown("**주요 특징값** (▲▼ = 정상 범위 이탈)")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"현재값": st.column_config.NumberColumn(format="%.4g")})

        st.markdown("**최근 검사 이력**")
        hist = meta.iloc[max(0, pos - 12):pos][["car_body", "spot", "date"]].copy()
        hist["판정점수"] = scores[hist.index]
        hist["AI 판정"] = np.where(pred[hist.index] == 1, "불량 의심", "정상")
        hist["UT 라벨"] = np.where(meta.fault.to_numpy()[hist.index] == 1, "불량", "정상")
        st.dataframe(hist.iloc[::-1].rename(columns={"car_body": "차체", "spot": "용접위치", "date": "생산일"}),
                     hide_index=True, width="stretch")

    monitor()

# ───────────────────────── 2. 모델 성능 ─────────────────────────
with tab_perf:
    mo, mt = load_csv("metrics_dev_oof.csv"), load_csv("metrics_test.csv")
    cols = ["model", "pr_auc", "recall", "precision", "f1", "false_alarm_rate", "miss_rate", "accuracy",
            "tp", "fp", "fn", "tn", "threshold"]
    ren = {"model": "모델", "pr_auc": "PR-AUC", "recall": "검출률(Recall)", "precision": "정밀도",
           "f1": "F1", "false_alarm_rate": "정상 오검출률", "miss_rate": "불량 미검출률", "accuracy": "정확도",
           "threshold": "임계값"}

    def fmt(df):
        d = df[cols].copy()
        d["model"] = d["model"].map(MODEL_KR)
        return d.rename(columns=ren).round(3)

    st.markdown("##### ① 개발셋 차체 그룹 5-fold 교차검증 (OOF) — 모델 선택·임계값 결정에 사용")
    st.dataframe(fmt(mo[mo.feature_set == fs]), hide_index=True, width="stretch")
    st.markdown("##### ② 시간순 홀드아웃 테스트셋 (2024-02-21 이후 차체 4대, 397점 / 불량 24) — 최종 1회 평가")
    tt = mt[(mt.feature_set == fs) & (mt.subset == "test_all")]
    st.dataframe(fmt(tt).assign(**{"PR-AUC 95%CI": tt["pr_auc_ci95"].values,
                                   "검출률 95%CI": tt["recall_ci95"].values}),
                 hide_index=True, width="stretch")
    st.markdown("##### ③ 편향 점검: 테스트셋에서 불량 편중 용접위치(spot 84, 73) 제외")
    st.dataframe(fmt(mt[(mt.feature_set == fs) & (mt.subset == "test_excl_biased_spots")]),
                 hide_index=True, width="stretch")
    st.caption("임계값은 OOF에서 F1 최대 기준으로 정했으며 테스트셋을 보고 조정하지 않았다. "
               "불량 24개로 평가하므로 신뢰구간이 넓다(부트스트랩 1,000회).")

    pr = load_csv("predictions.csv")
    c1, c2 = st.columns(2)
    for col, split, title in [(c1, "dev_oof", "PR 곡선 — OOF"), (c2, "test", "PR 곡선 — 테스트셋")]:
        fig = go.Figure()
        for mname in ["Rule", "LogReg", "RandomForest", "XGBoost"]:
            d = pr[(pr.split == split) & (pr.model == mname) & (pr.feature_set == fs)]
            p, rc, _ = precision_recall_curve(d.fault, d.score)
            fig.add_trace(go.Scatter(x=rc, y=p, name=MODEL_KR[mname], line_shape="hv"))
        fig.add_hline(y=d.fault.mean(), line_dash="dot", annotation_text="무작위 기준")
        fig.update_layout(title=title, xaxis_title="Recall", yaxis_title="Precision", height=380)
        col.plotly_chart(fig, width="stretch")

    e = simulate(meta.fault.values, scores, thr, pp)
    c1, c2 = st.columns([1, 2])
    with c1:
        cm = np.array([[e["tn"], e["fp"]], [e["fn"], e["tp"]]])
        fig = go.Figure(go.Heatmap(z=cm, x=["정상 판정", "불량 판정"], y=["실제 정상", "실제 불량"],
                                   text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(title=f"혼동행렬 (현재 기준 {thr:.3f}, 테스트셋)", height=340, yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with c2:
        imp = load_csv("feature_importance.csv")
        d = imp[(imp.model == "RandomForest") & (imp.feature_set == fs)].sort_values("perm_mean").tail(15)
        fig = go.Figure(go.Bar(x=d.perm_mean, y=[f"{f} · {describe_feature(f)}" for f in d.feature],
                               error_x=dict(array=d.perm_std), orientation="h", marker_color="#72B7B2"))
        fig.update_layout(title="특징 중요도 (랜덤포레스트, 테스트셋 순열 중요도 = PR-AUC 감소량)", height=420,
                          margin=dict(l=10))
        st.plotly_chart(fig, width="stretch")

# ───────────────────────── 3. 생산성 시뮬레이션 ─────────────────────────
with tab_sim:
    st.markdown("AI가 **불량 의심**으로 판정한 용접점만 초음파(UT) 재검사한다고 가정. "
                "검출률·오검출률은 테스트셋 측정값이고, **차체 1,000대 환산**은 사이드바의 가정 공정 불량률로 계산합니다.")
    y = meta.fault.values
    e = simulate(y, scores, thr, pp)
    k = st.columns(6)
    k[0].metric("불량 검출률", f"{e['recall']:.1%}")
    k[1].metric("정상 오검출률", f"{e['false_alarm_rate']:.1%}")
    k[2].metric("재검사 대상 (1,000대당)", f"{e['extra_ut_per_1000_bodies']:,.0f} 점")
    k[3].metric("불량 유출 (1,000대당)", f"{e['escaped_per_1000_bodies']:,.0f} 점")
    k[4].metric("UT 작업시간 (1,000대당)", f"{e['ut_hours_per_1000_bodies']:,.1f} h",
                delta=f"전수검사 대비 -{e['ut_time_saving_vs_full']:.0%}", delta_color="normal")
    k[5].metric("택트 대응 필요 검사원", f"{e['inspectors_needed']:.1f} 명")

    sw = sweep(y, scores, pp, 300)
    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sw.flag_rate * 100, y=sw.recall * 100, name="AI 선별 검사", mode="lines"))
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="무작위 샘플링", line=dict(dash="dot", color="gray")))
    fig.add_trace(go.Scatter(x=[e["flag_rate"] * 100], y=[e["recall"] * 100], name="현재 기준",
                             mode="markers", marker=dict(size=14, color=NG, symbol="star")))
    fig.update_layout(title="재검사 비율 vs 불량 검출률 (가정 불량률 기준)", xaxis_title="재검사 대상 비율 [%]",
                      yaxis_title="불량 검출률 [%]", height=400)
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sw.threshold, y=sw.relative_cost, name="상대 비용", mode="lines"))
    fig.add_vline(x=thr, line_color=NG, annotation_text="현재 기준")
    best = sw.loc[sw.relative_cost.idxmin()]
    fig.add_vline(x=best.threshold, line_dash="dot", annotation_text="테스트셋 비용 최소(사후 참고)")
    fig.update_layout(title=f"가상 비용 = 오검출 + {pp.cost_ratio_fn_fp:g} × 유출", xaxis_title="임계값",
                      yaxis_title="상대 비용 (오검출 1건 = 1)", height=400)
    c2.plotly_chart(fig, width="stretch")

    st.markdown("##### 판정 정책 비교 (기준값은 개발셋 OOF로 결정 → 테스트셋에 적용, 기본 공정조건)")
    pol = load_csv("inspection_policies.csv")
    pol = pol[(pol.model == model) & (pol.feature_set == fs)].copy()  # 선택한 모델·특징 세트의 정책만
    show = pol[["policy", "threshold", "test_recall", "test_false_alarm_rate", "test_tp", "test_fp", "test_fn",
                "test_ut_time_saving_vs_full", "test_inspectors_needed"]]
    st.dataframe(show.rename(columns={"policy": "정책", "threshold": "기준값", "test_recall": "검출률",
                                      "test_false_alarm_rate": "오검출률", "test_tp": "검출", "test_fp": "오검출",
                                      "test_fn": "미검출", "test_ut_time_saving_vs_full": "전수UT 대비 절감",
                                      "test_inspectors_needed": "필요 검사원"}).round(3),
                 hide_index=True, width="stretch")

# ───────────────────────── 4. 데이터 분석 ─────────────────────────
with tab_eda:
    dq = json.loads((C.RESULT_DIR / "data_quality.json").read_text(encoding="utf-8"))
    c = st.columns(5)
    c[0].metric("원본 용접 수", dq["n_rows"])
    c[1].metric("정상 / 불량", f"{dq['n_normal']} / {dq['n_fault']}")
    c[2].metric("차체 / 용접위치", f"{dq['n_car_bodies']} / {dq['n_spots']}")
    c[3].metric("완전 중복 제거", dq["exact_duplicates_removed"])
    c[4].metric("가압력 결측", dq["force_missing_rows"])
    for f, cap in [("fig01_label_and_carbody.png", "판정 분포와 차체별 수량"),
                   ("fig02_spot_fault.png", "용접 위치별 불량 — 소수 위치에 불량이 편중"),
                   ("fig03_length_confound.png", "신호 길이는 품질이 아닌 용접 스케줄(위치)을 반영"),
                   ("fig04_waveform_same_spot.png", "같은 위치 내 정상(파랑) vs 불량(빨강) 파형"),
                   ("fig06_feature_univariate.png", "단일 특징 판별력 (개발셋)")]:
        st.image(str(C.FIG_DIR / f), caption=cap)
    st.dataframe(load_csv("feature_univariate.csv").round(3), hide_index=True, width="stretch")

# ───────────────────────── 5. 저장 ─────────────────────────
with tab_exp:
    out = meta[["row_id", "date", "car_body", "spot", "fault"]].copy()
    out.insert(0, "seq", np.arange(1, N + 1))
    out["model"] = MODEL_KR[model]
    out["feature_set"] = fs
    out["score"] = scores
    out["threshold"] = thr
    out["ai_decision"] = np.where(pred == 1, "불량의심(재검사)", "정상")
    out["ut_label"] = np.where(out.fault == 1, "불량", "정상")
    out["result"] = np.select([(pred == 1) & (out.fault == 1), (pred == 1) & (out.fault == 0),
                               (pred == 0) & (out.fault == 1)], ["검출(TP)", "오검출(FP)", "미검출(FN)"], "정상통과(TN)")
    upto = st.checkbox("현재 재생 위치까지만 저장", value=False)
    if upto:
        out = out.iloc[:st.session_state.pos]
    st.dataframe(out.tail(20), hide_index=True, width="stretch")
    st.download_button("📄 CSV 저장", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="weldq_inspection_log.csv", mime="text/csv")
    summary = pd.DataFrame([{k: v for k, v in simulate(out.fault.values, out.score.values, thr, pp).items()}]).T
    summary.columns = ["값"]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        out.to_excel(w, sheet_name="검사결과", index=False)
        summary.to_excel(w, sheet_name="요약")
        pd.DataFrame([vars(pp)]).T.rename(columns={0: "가상 공정조건"}).to_excel(w, sheet_name="공정조건")
    st.download_button("📊 Excel 저장", buf.getvalue(), file_name="weldq_inspection_log.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
