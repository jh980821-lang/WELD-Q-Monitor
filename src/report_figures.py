"""데이터 분석(EDA) 및 결과 그래프 생성 → results/figures/*.png, results/*.csv

실행:  python -m src.report_figures   (src.train, src.inspection 실행 후)
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import confusion_matrix, precision_recall_curve

from . import config as C
from .data_loader import build_dataset, data_quality_report, load_raw
from .features import SpotReference, describe_feature, feature_matrix
from .models import MODEL_KR
from .train import get_static

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
C_OK, C_NG = "#4C78A8", "#E45756"
MODELS = ["Rule", "LogReg", "RandomForest", "XGBoost"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def eda(data):
    m = data.meta
    meta_raw, sig_raw = load_raw()
    rep = data_quality_report(meta_raw, sig_raw)
    rep.update({"n_after_dedup": len(m), "exact_duplicates_removed": int(m["exact_duplicate_removed"].iloc[0]),
                "force_missing_rows": int(m["force_missing"].sum()),
                "force_missing_fault_rate": float(m.loc[m.force_missing == 1, "fault"].mean()),
                "force_present_fault_rate": float(m.loc[m.force_missing == 0, "fault"].mean()),
                "length_std_within_spot_median": float(m.groupby("spot")["length"].std().median()),
                "spots_with_fault": int((m.groupby("spot")["fault"].sum() > 0).sum())})
    with open(C.RESULT_DIR / "data_quality.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    # 1. 차체별 수량·불량
    g = m.groupby("car_body").agg(n=("fault", "size"), ng=("fault", "sum"), date=("date", "min"),
                                  split=("split", "first"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 3]})
    ax[0].bar(["정상", "불량"], [(m.fault == 0).sum(), m.fault.sum()], color=[C_OK, C_NG])
    for i, v in enumerate([(m.fault == 0).sum(), m.fault.sum()]):
        ax[0].text(i, v, f"{v}\n({v / len(m):.1%})", ha="center", va="bottom")
    ax[0].set_title("판정 분포 (중복 제거 후)")
    ax[0].set_ylim(0, len(m) * 1.15)
    x = np.arange(len(g))
    ax[1].bar(x, g.n - g.ng, color=C_OK, label="정상")
    ax[1].bar(x, g.ng, bottom=g.n - g.ng, color=C_NG, label="불량")
    ax[1].set_xticks(x, [f"{i}\n{d:%y.%m}" for i, d in zip(g.index, g.date)], fontsize=7)
    ax[1].axvline(np.where(g.split == "test")[0].min() - 0.5 if (g.split == "test").any() else 0,
                  color="k", ls="--")
    ax[1].set_title("차체별 용접점 수 (점선 오른쪽 = 시간순 테스트셋)")
    ax[1].legend()
    save(fig, "fig01_label_and_carbody.png")

    # 2. 용접 위치별 불량
    s = m.groupby("spot")["fault"].agg(["size", "sum", "mean"]).sort_values("sum", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(s.index.astype(str), s["sum"], color=C_NG)
    ax2 = ax.twinx()
    ax2.plot(s.index.astype(str), s["mean"] * 100, "ko-", ms=4)
    ax2.set_ylabel("불량률 [%]")
    ax.set_ylabel("불량 수")
    ax.set_xlabel("용접 위치(spot) 번호")
    ax.set_title(f"불량이 많은 용접 위치 상위 20 (불량 발생 위치 {rep['spots_with_fault']}/158개)")
    save(fig, "fig02_spot_fault.png")

    # 3. 신호 길이 = 용접 스케줄 (spot 이 결정)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.arange(400, 940, 20)
    ax[0].hist(m.loc[m.fault == 0, "length"], bins, color=C_OK, alpha=.7, density=True, label="정상")
    ax[0].hist(m.loc[m.fault == 1, "length"], bins, color=C_NG, alpha=.7, density=True, label="불량")
    ax[0].set_title("신호 길이 분포 (불량이 길어 보임)")
    ax[0].set_xlabel("유효 길이 [step]")
    ax[0].legend()
    sm = m.groupby("spot").agg(L=("length", "mean"), Ls=("length", "std"), r=("fault", "mean"))
    ax[1].scatter(sm.L, sm.r * 100, c=C_NG, s=18)
    ax[1].set_xlabel("spot 의 신호 길이 [step]")
    ax[1].set_ylabel("spot 불량률 [%]")
    ax[1].set_title(f"같은 spot 내 길이 표준편차 중앙값 = {rep['length_std_within_spot_median']:.0f}\n"
                    "→ 길이는 품질이 아니라 '용접 위치(스케줄)'를 나타냄")
    save(fig, "fig03_length_confound.png")

    # 4. 같은 spot 내 정상 vs 불량 파형 (편중 spot 1개 + 일반 spot 1개)
    cand = m.groupby("spot")["fault"].agg(["sum", "size"])
    normal_spot = cand[(cand["sum"] >= 2) & (cand["sum"] < cand["size"]) & ~cand.index.isin(C.BIASED_SPOTS)]
    spots = [C.BIASED_SPOTS[0], normal_spot.sort_values("sum", ascending=False).index[0]]
    fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex="col")
    for j, sp in enumerate(spots):
        idx = np.where(m.spot == sp)[0]
        L = int(m.length.iloc[idx[0]])
        for i, (key, kr) in enumerate([("voltage", "전압"), ("current", "전류"), ("force", "가압력")]):
            for k in idx:
                ng = m.fault.iloc[k] == 1
                ax[i, j].plot(data.signals[key][k, :L + 5], color=C_NG if ng else C_OK,
                              alpha=.9 if ng else .45, lw=1.2 if ng else .8)
            ax[i, j].set_ylabel(f"{kr} (정규화)")
        n_ng = int(m.fault.iloc[idx].sum())
        ax[0, j].set_title(f"spot {sp}: 정상 {len(idx) - n_ng} / 불량 {n_ng} (빨강)")
        ax[2, j].set_xlabel("시간 [step]")
    save(fig, "fig04_waveform_same_spot.png")

    # 5. 결측: 가압력
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ct = pd.crosstab(m.force_missing.map({0: "가압력 있음", 1: "가압력 전체 0(결측)"}), m.fault)
    (ct.div(ct.sum(axis=1), axis=0) * 100)[1].plot.bar(ax=ax, color=C_NG, rot=0)
    for i, (k, r) in enumerate(ct.iterrows()):
        ax.text(i, r[1] / r.sum() * 100, f"n={r.sum()}, 불량 {r[1]}", ha="center", va="bottom")
    ax.set_ylabel("불량률 [%]")
    ax.set_title("가압력 신호 결측 여부별 불량률")
    save(fig, "fig05_force_missing.png")
    return rep


def univariate(data, st):
    """특징 하나씩의 판별력: AUC(=Mann-Whitney U / n1n0). 0.5=무의미, 1 또는 0에 가까울수록 유효.
    개발(dev) 데이터만 사용 (테스트셋 정보 사용 금지)."""
    dev_mask = (data.meta.split == "dev").to_numpy()
    dev = data.subset(dev_mask)
    ref = SpotReference().fit(dev)
    X = feature_matrix(dev, st[dev_mask].reset_index(drop=True), ref, is_train=True)
    y = dev.y
    rows = []
    for c in X.columns:
        a, b = X.loc[y == 1, c].dropna(), X.loc[y == 0, c].dropna()
        if len(a) < 5 or a.nunique() + b.nunique() < 3:
            continue
        u, p = mannwhitneyu(a, b)
        auc = u / (len(a) * len(b))
        rows.append({"feature": c, "설명": describe_feature(c), "auc": auc, "auc_strength": abs(auc - .5),
                     "p_value": p, "median_ok": b.median(), "median_ng": a.median()})
    df = pd.DataFrame(rows).sort_values("auc_strength", ascending=False)
    df.to_csv(C.RESULT_DIR / "feature_univariate.csv", index=False, encoding="utf-8-sig")
    top = df.head(8).feature.tolist()
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, c in zip(axs.ravel(), top):
        ax.boxplot([X.loc[y == 0, c].dropna(), X.loc[y == 1, c].dropna()], tick_labels=["정상", "불량"],
                   showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#ddd"))
        auc = df.set_index("feature").loc[c, "auc"]
        ax.set_title(f"{c}\n{describe_feature(c)} (AUC {auc:.2f})", fontsize=9)
    save(fig, "fig06_feature_univariate.png")
    return df


def results_figs():
    pr = pd.read_csv(C.RESULT_DIR / "predictions.csv")
    mt = pd.read_csv(C.RESULT_DIR / "metrics_test.csv")
    pr = pr[pr.feature_set == "full"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, split in enumerate(["dev_oof", "test"]):
        for mname in MODELS:
            d = pr[(pr.split == split) & (pr.model == mname)]
            p, r, _ = precision_recall_curve(d.fault, d.score)
            from sklearn.metrics import average_precision_score
            ax[j].step(r, p, where="post", label=f"{MODEL_KR[mname]} (AP {average_precision_score(d.fault, d.score):.2f})")
        base = d.fault.mean()
        ax[j].axhline(base, color="gray", ls=":", label=f"무작위 기준 ({base:.3f})")
        ax[j].set_xlabel("Recall (불량 검출률)")
        ax[j].set_ylabel("Precision (판정 정밀도)")
        ax[j].set_title("개발셋 차체 그룹 5-fold OOF" if split == "dev_oof" else "시간순 홀드아웃 테스트셋")
        ax[j].legend(fontsize=8)
    save(fig, "fig07_pr_curves.png")

    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, mname in zip(axs, MODELS):
        r = mt[(mt.model == mname) & (mt.feature_set == "full") & (mt.subset == "test_all")].iloc[0]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(cm, cmap="Blues")
        for (i, k), v in np.ndenumerate(cm):
            ax.text(k, i, int(v), ha="center", va="center", fontsize=14,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["정상 판정", "불량 판정"])
        ax.set_yticks([0, 1], ["실제 정상", "실제 불량"])
        ax.grid(False)
        ax.set_title(f"{MODEL_KR[mname]}\nR {r.recall:.2f} / P {r.precision:.2f} / 오검출 {r.false_alarm_rate:.1%}",
                     fontsize=9)
    save(fig, "fig08_confusion_test.png")

    imp = pd.read_csv(C.RESULT_DIR / "feature_importance.csv")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (col, mname, title) in zip(axs, [("perm_mean", "RandomForest", "랜덤포레스트 순열 중요도 (테스트셋 PR-AUC 감소량)"),
                                             ("impurity", "RandomForest", "랜덤포레스트 불순도 중요도 (학습 기준)")]):
        d = imp[(imp.model == mname) & (imp.feature_set == "full")].sort_values(col, ascending=False).head(15)[::-1]
        ax.barh([f"{f} ({describe_feature(f)})" for f in d.feature], d[col],
                xerr=d["perm_std"] if col == "perm_mean" else None, color="#72B7B2")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    save(fig, "fig09_feature_importance.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for mname in ["RandomForest", "XGBoost", "LogReg"]:
        sw = pd.read_csv(C.RESULT_DIR / f"tradeoff_test_{mname}.csv").sort_values("flag_rate")
        ax[0].plot(sw.flag_rate * 100, sw.recall * 100, label=MODEL_KR[mname])
        ax[1].plot(sw.false_alarm_rate * 100, sw.miss_rate * 100, label=MODEL_KR[mname])
    ax[0].plot([0, 100], [0, 100], "k:", label="무작위 샘플링 검사")
    ax[0].set_xlabel("재검사 대상 비율 [%] (= 추가 UT 작업량)")
    ax[0].set_ylabel("불량 검출률 [%]")
    ax[0].set_title("검사량 대비 불량 검출 (테스트셋)")
    ax[0].legend()
    ax[1].set_xlabel("정상 오검출률 [%]")
    ax[1].set_ylabel("불량 미검출률 [%]")
    ax[1].set_title("오검출 vs 미검출 Trade-off")
    ax[1].legend()
    save(fig, "fig10_tradeoff.png")


def main():
    data = build_dataset()
    st = get_static(data)
    rep = eda(data)
    uni = univariate(data, st)
    results_figs()
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(uni.head(15).round(3).to_string())


if __name__ == "__main__":
    main()
