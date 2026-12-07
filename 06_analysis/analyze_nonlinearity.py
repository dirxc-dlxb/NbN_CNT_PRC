"""STEP 2-1 | 06_analysis/circuit_voltages.csv에서 정적 I–V 비선형성 평가.
Stenning et al., Nat. Commun. 15, 7377 (2024), doi:10.1038/s41467-024-50633-1.
원 논문의 지연 입력 대신 현재 전류 한 개만 사용한다. 시간 기억이나 과제 성능을 측정하지 않는다.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.linear_model import LinearRegression

# GPT 활용 기록 | 2026-12-07 | GPT가 제안한 초안에 이어 사용자가 보낸 질문 원문
# 앞서 validate_circuit.py를 이용해서 생성한 circuit_voltages.csv 파일을 활용해 NbN–CNT 네트워크의 비선형성을 정량적으로 분석하고 싶어.
#
# Stenning et al. (Nature Communications, 2024)의 비선형성 평가 방법을 참고해서 현재 입력 전류와 출력 전압 사이의 선형 회귀를 수행하고, 결정계수 R²를 이용해 NL = 1 − R²로 정적 비선형성을 정의하려고 해.
#
# sklearn의 LinearRegression을 이용해서 각 전극쌍의 I–V 데이터에 대해 절편을 포함한 선형 회귀를 수행해줘. 실험값과 등가회로 계산값을 각각 분석하고, 전체 전류 범위인 0.01~3.00 mA와 저전류 범위인 0.01~1.50 mA를 구분해서 계산해줘.
#
# 각 조건에서 선형 회귀 기울기, 절편, R², NL, RMSE, 전압의 최댓값과 최솟값의 차이를 계산하고, 실험값과 모델값의 비선형성 차이도 NL_model − NL_exp로 계산해줘. 전압 변화가 없는 경우에는 NL을 NaN으로 처리해줘.
#
# 결과는 pandas DataFrame으로 정리해서 CSV 파일로 저장하고, matplotlib을 이용해 실험값과 모델값의 NL heatmap, 온도에 따른 NL 변화 그래프, 원본 I–V 데이터와 선형 회귀선의 비교 그래프, 실험과 모델의 NL 차이 heatmap을 생성해줘.
#
# 모든 그래프는 PNG와 PDF로 저장하고, 새로운 파일인 analyze_nonlinearity.py에 함수 형태로 구현해줘.

HERE = Path(__file__).resolve().parent
PAIRS = ["V12", "V13", "V14", "V32", "V24", "V34"]
TEMPS = np.arange(2, 6.1, 0.5)
RANGES = {"full": 3.0, "low": 1.5}
SOURCES = {"exp": "Exp_V", "model": "Model_V"}
LABEL = {"exp": "Experiment", "model": "Circuit model"}
COLORS = plt.get_cmap("rainbow_r")(np.linspace(0, 1, len(TEMPS)))
COLORS[:, :3] *= .82


def fit_curve(current_mA, voltage_V):
    """한 곡선의 지표와 회귀선 전압(V)을 반환한다."""
    # GPT 반영: 절편을 포함하고 A와 V로 피팅해 기울기의 단위를 Ω으로 맞춘다.
    x = np.asarray(current_mA, dtype=float).reshape(-1, 1) / 1000
    y = np.asarray(voltage_V, dtype=float)
    if y.shape != (len(x),) or len(x) < 2 or np.ptp(x) == 0:
        raise ValueError("서로 다른 전류 두 점 이상과 같은 길이의 전압이 필요합니다.")
    reg = LinearRegression(fit_intercept=True).fit(x, y)
    pred = reg.predict(x)
    span = np.ptp(y)
    # 상수 출력의 R²는 정의되지 않으므로 sklearn의 기본 대체값을 쓰지 않는다.
    r2 = reg.score(x, y) if span > 0 else np.nan
    return dict(n=len(y), slope_ohm=reg.coef_[0], intercept_mV=1000*reg.intercept_,
                R2=r2, NL=1-r2, RMSE_mV=1000*np.sqrt(np.mean((y-pred)**2)),
                span_mV=1000*span), pred


def analyze(df):
    """지표, 대응하는 NL 차이, 그래프에 쓰는 곡선을 반환한다."""
    cols = ["T_K", "I_mA", "Exp_V", "Model_V"]
    df = df[["pair"]+cols].copy()
    df[cols] = df[cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df[cols].to_numpy()).all() or len(df) != 16200:
        raise ValueError("입력 16,200행과 결측값을 확인하세요.")
    rows, curves = [], {}
    groups = df.groupby(["pair", "T_K"])
    for pair in PAIRS:
        for t in TEMPS:
            g = groups.get_group((pair,t)).sort_values("I_mA")
            x = g.I_mA.to_numpy()
            if len(x) != 300 or not np.allclose(x, np.arange(1,301)/100, rtol=0, atol=1e-9):
                raise ValueError(f"{pair} {t:g} K 전류 격자 오류")
            # GPT 반영: 두 구간은 각각 새로 적합한다. 저전류 회귀에 고전류를 포함하지 않는다.
            for region, end in RANGES.items():
                mask = x <= end + 1e-9
                for source, col in SOURCES.items():
                    y = g[col].to_numpy()[mask]
                    stats, pred = fit_curve(x[mask], y)
                    rows.append(dict(pair=pair,T_K=t,region=region,source=source,
                                     I_min_mA=.01,I_max_mA=end,**stats))
                    curves[region,source,pair,t] = (x[mask], y*1000, pred*1000)
    metrics = pd.DataFrame(rows)
    # GPT 반영: 조건을 키로 묶어 행 순서와 무관하게 모델에서 실험을 뺀다.
    diff = metrics.pivot(index=["pair","T_K","region"],columns="source",values="NL")
    diff = diff.rename(columns={"exp":"NL_exp","model":"NL_model"}).reset_index()
    diff["Delta_NL"] = diff.NL_model - diff.NL_exp
    return metrics, diff, curves


def save(fig, folder, name, dpi):
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=dpi,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)


def heatmap(table, folder, dpi, delta=False):
    # GPT 반영: NL은 0~1 공통 눈금, 차이는 0 중심의 대칭 눈금. 회색은 미정의 값.
    field = "Delta_NL" if delta else "NL"
    valid = table[field].dropna().abs()
    bound = valid.max() if delta and len(valid) and valid.max()>0 else 1
    cmap = plt.get_cmap("RdBu_r" if delta else "viridis").copy()
    cmap.set_bad("#eeeeee")
    fig, axes = plt.subplots(1 if delta else 2,2,squeeze=False,figsize=(14,6 if delta else 11),
                             constrained_layout=True)
    fig.suptitle("ΔNL  ·  Model − experiment" if delta else "Static nonlinearity  ·  1 − R²",
                 fontsize=17)
    for row, source in enumerate([None] if delta else SOURCES):
        for ax,(region,end) in zip(axes[row],RANGES.items()):
            sub = table[table.region==region]
            if not delta:
                sub = sub[sub.source==source]
            a = sub.pivot(index="T_K",columns="pair",values=field).loc[TEMPS,PAIRS].to_numpy()
            im = ax.imshow(a,cmap=cmap,vmin=-bound if delta else 0,vmax=bound,aspect="auto")
            ax.set_xticks(range(6),PAIRS)
            ax.set_yticks(range(9),[f"{t:g}" for t in TEMPS])
            ax.set_ylabel("Temperature (K)")
            ax.set_title(f"{LABEL.get(source,'')}   0.01–{end:.2f} mA")
            for (i,j),v in np.ndenumerate(a):
                rgb = cmap(im.norm(v))[:3]
                ink = "black" if np.dot(rgb,[.299,.587,.114])>.52 else "white"
                ax.text(j,i,"N/A" if np.isnan(v) else f"{v:.3g}",ha="center",va="center",
                        color=ink,fontsize=9)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.88,label=field)
    save(fig,folder,"nonlinearity_difference" if delta else "nonlinearity_heatmap",dpi)


def panels(title, handles, ncol):
    fig, axes = plt.subplots(2,3,figsize=(15,8.6))
    fig.subplots_adjust(top=.81,bottom=.09,left=.073,right=.98,wspace=.30,hspace=.4)
    fig.suptitle(title,fontsize=16,y=.98)
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.94),
               ncol=ncol,frameon=False)
    for ax,pair in zip(axes.flat,PAIRS):
        ax.set_title(pair,loc="left",fontweight="bold")
        ax.grid(alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return fig,axes


def plot_temperature(metrics,folder,dpi):
    handles = [Line2D([],[],color=c,marker=m,ls=ls,label=LABEL[s]+"  ·  "+reg)
               for s,c in [("exp","#126587"),("model","#c24721")]
               for reg,m,ls in [("full","o","-"),("low","s","--")]]
    fig,axes = panels("Static nonlinearity by temperature   |   Full ≤ 3.00 mA   ·   Low ≤ 1.50 mA",
                      handles,4)
    for ax,p in zip(axes.flat,PAIRS):
        for (s,r),h in zip([(s,r) for s in SOURCES for r in RANGES],handles):
            g = metrics[(metrics.pair==p)&(metrics.source==s)&(metrics.region==r)].sort_values("T_K")
            ax.plot(g.T_K,g.NL,color=h.get_color(),marker=h.get_marker(),ls=h.get_linestyle(),
                    ms=5,mfc="white")
        ax.set(xlabel="Temperature (K)",ylabel="Static NL",xticks=TEMPS,ylim=(-.02,1.02))
    save(fig,folder,"nonlinearity_temperature",dpi)


def plot_fits(curves,folder,dpi):
    # 실험과 모델, 두 전류 구간을 분리해 한 그림에 36개 곡선이 겹치지 않게 한다.
    handles = [Line2D([],[],color=c,lw=2.6,label=f"{t:g} K") for t,c in zip(TEMPS,COLORS)]
    for region,end in RANGES.items():
        for source in SOURCES:
            fig,axes = panels(f"{LABEL[source]}   |   0.01–{end:.2f} mA   |   Points: I–V data    Lines: linear fits",handles,9)
            for ax,p in zip(axes.flat,PAIRS):
                for t,c in zip(TEMPS,COLORS):
                    x,y,pred = curves[region,source,p,t]
                    ax.plot(x,y,".",ms=2.6,color=c,alpha=.75)
                    ax.plot(x,pred,color=c,lw=1.1)
                ax.axhline(0,color=".45",ls=":",lw=.8)
                ax.set(xlabel="Current (mA)",ylabel="Voltage (mV)")
            save(fig,folder,f"linear_fitting_{source}_{region}",dpi)


def main(input_csv=HERE/"circuit_voltages.csv", output_dir=HERE, dpi=300):
    folder = Path(output_dir)
    figures = folder/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    metrics,diff,curves = analyze(pd.read_csv(input_csv,encoding="utf-8-sig"))
    for frame,name in [(metrics,"metrics"),(diff,"difference")]:
        frame.to_csv(folder/f"nonlinearity_{name}.csv",index=False,encoding="utf-8-sig",na_rep="NaN")
    heatmap(metrics,figures,dpi)
    heatmap(diff,figures,dpi,delta=True)
    plot_temperature(metrics,figures,dpi)
    plot_fits(curves,figures,dpi)
    print(f"완료 | 지표 {len(metrics)}행 | 차이 {len(diff)}행 | NL 미정의 {metrics.NL.isna().sum()}행")
    print("저전류 구간 실험 NL")
    print(metrics[(metrics.source=="exp")&(metrics.region=="low")].pivot(
        index="T_K",columns="pair",values="NL")[PAIRS].round(4).to_string())
    print("저장 위치",folder)
    return metrics,diff


if __name__ == "__main__":
    main()
