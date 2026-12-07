"""STEP 2-2 | 06_analysis/circuit_voltages.csv → 정적 출력의 선형 차원.
Python 3.11, NumPy, pandas, Matplotlib. 모듈을 import할 때는 분석하지 않는다.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# GPT 활용 기록 | 2026-12-07 | GPT 초안 검토 후 사용자가 보낸 질문 원문
# 앞서 생성한 circuit_voltages.csv를 활용해서 NbN–CNT 네트워크의 출력 전압 사이의 상관관계와 유효 차원을 분석하고 싶어.
#
# 각 온도에서 V12, V13, V14, V32, V24, V34를 열로 갖는 State Matrix를 구성하고, 실험 데이터와 등가회로 계산 데이터를 각각 분석해줘. 기존과 동일하게 전체 전류 범위와 0.01~1.50 mA의 저전류 범위를 구분해줘.
#
# 우선 Pearson correlation matrix를 계산해서 출력 채널 사이의 상관관계를 확인하고 싶어. 이후 각 열의 평균을 제거한 데이터와 평균 제거 후 표준편차로 정규화한 데이터를 각각 사용해서 numpy.linalg.svd를 수행해줘.
#
# 각 특이값의 제곱을 전체 특이값 제곱합으로 나누어 설명 분산 비율을 구하고, Participation Ratio를 이용해서 유효 차원을 계산해줘. 수치적 rank도 함께 계산하고 등가회로 모델의 rank가 이론적으로 3 이하인지 검증해줘.
#
# 결과는 CSV로 저장하고, correlation heatmap, singular value spectrum, 온도에 따른 effective dimensionality 변화를 matplotlib으로 시각화해줘. 실험값과 모델값을 비교할 수 있도록 구성하고 모든 그래프는 PNG와 PDF로 저장해줘.
#
# 파일명은 analyze_dimensionality.py로 하고 함수 형태로 구현해줘.

HERE = Path(__file__).resolve().parent
PAIRS = ["V12","V13","V14","V32","V24","V34"]
TEMPS = np.arange(2, 6.1, .5)
REGIONS = {"full": 300, "low": 150}
SOURCES = {"exp": "Exp_V", "model": "Model_V"}
MODES = ("centered", "standardized")
STYLE = {"exp": ("#126587", "o", "-", "Experiment"),
         "model": ("#cc5026", "s", "--", "Circuit model")}


def state_matrix(frame, column):
    """온도 하나의 행을 I_mA로 정렬한 300 × 6 전압 표(V)."""
    # GPT 반영: 입력 CSV의 행 순서에 의존하지 않고 같은 전류끼리 대응시킨다.
    x = frame.pivot(index="I_mA", columns="pair", values=column).sort_index()
    x = x.reindex(columns=PAIRS)
    if len(x)!=300 or not np.allclose(x.index, np.arange(1,301)/100, rtol=0, atol=1e-9):
        raise ValueError("전류 격자가 0.01~3.00 mA, 0.01 mA 간격인지 확인하세요.")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError(f"{column}: 누락된 전류·전극쌍 또는 비유한값이 있습니다.")
    return x


def prepare(X):
    """상수 열은 중심화와 표준화 모두 0으로 두고 상관계수는 미정으로 둔다."""
    X = np.asarray(X, dtype=float)
    centered = X - X.mean(axis=0)
    centered[:, np.ptp(X,axis=0)==0] = 0.0
    std = centered.std(axis=0, ddof=0)
    z = np.divide(centered, std, out=np.zeros_like(centered), where=std>0)
    # GPT 반영: 모집단 표준편차로 표준화했으므로 Pearson 행렬의 분모는 N이다.
    corr = np.clip(z.T @ z / len(z), -1, 1)
    corr[std==0,:] = np.nan
    corr[:,std==0] = np.nan
    return corr, {"centered": centered, "standardized": z}, std


def svd_metrics(A):
    """특이값, 분산 비율, 참여비, 수치 rank, 절대 특이값 허용오차."""
    s = np.linalg.svd(A, full_matrices=False, compute_uv=False)
    # GPT 반영: NumPy 기본 matrix_rank 방식. rank를 3으로 강제하지 않는다.
    tol = s[0] * max(A.shape) * np.finfo(s.dtype).eps
    rank = int(np.count_nonzero(s > tol))
    if s[0] == 0:
        return s, np.full_like(s,np.nan), np.nan, rank, tol
    weights = (s/s[0])**2
    ratio = weights / weights.sum()
    return s, ratio, 1.0/np.sum(ratio**2), rank, tol


def analyze(df):
    """요약, 특이값, Pearson 행렬, 전류별 상태 표를 DataFrame으로 반환한다."""
    df = df[["pair","T_K","I_mA","Exp_V","Model_V"]].copy()
    for key in df.columns[1:]:
        df[key] = pd.to_numeric(df[key], errors="raise")
    if (set(df.pair)!=set(PAIRS) or set(df.T_K)!=set(TEMPS)
            or df.I_mA.isna().any() or df.duplicated(["pair","T_K","I_mA"]).any()):
        raise ValueError("6개 전극쌍, 9개 온도, 전류점 중복 및 결측 여부를 확인하세요.")
    summaries, spectra, correlations, states = [], [], [], []
    for t in TEMPS:
        part = df[df.T_K==t]
        for source,column in SOURCES.items():
            full = state_matrix(part,column)
            for region,n in REGIONS.items():
                # GPT 반영: 저전류 구간을 먼저 선택한 다음 평균과 표준편차를 새로 계산한다.
                block = full.iloc[:n]
                key = dict(T_K=t, source=source, region=region)
                states.append(block.reset_index().assign(**key))
                corr, matrices, std = prepare(block.to_numpy())
                for pair,row in zip(PAIRS,corr):
                    correlations.append(dict(**key, pair=pair, **dict(zip(PAIRS,row))))
                for mode,A in matrices.items():
                    s,p,pr,rank,tol = svd_metrics(A)
                    meta = dict(**key, mode=mode)
                    status = ("PASS" if rank<=3 else "CHECK") if source=="model" else "N/A"
                    summaries.append(dict(**meta,n=n,rank=rank,rank_tol=tol,
                        D_eff=pr,variance_after_3=p[3:].sum(),model_rank_check=status,
                        constant_pairs="|".join(np.array(PAIRS)[std==0])))
                    for i,(value,ratio) in enumerate(zip(s,p),1):
                        spectra.append(dict(**meta,component=i,sigma=value,
                            variance_ratio=ratio,above_tol=bool(value>tol)))
    return (pd.DataFrame(summaries),pd.DataFrame(spectra),
            pd.DataFrame(correlations),pd.concat(states,ignore_index=True))


def save(fig, folder, stem, dpi):
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{stem}.{ext}", dpi=dpi, bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def plot_correlations(corr,folder,dpi):
    # 온도마다 실험과 모델을 좌우로 비교할 수 있도록 3개 온도씩 나눈다.
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#dddddd")
    for region,n in REGIONS.items():
        for start in (0,3,6):
            fig,axes = plt.subplots(3,2,figsize=(10.5,13),constrained_layout=True)
            fig.suptitle(f"Pearson correlation   |   0.01–{n/100:.2f} mA",fontsize=16)
            for row,t in enumerate(TEMPS[start:start+3]):
                for ax,src in zip(axes[row],SOURCES):
                    g = corr[(corr.region==region)&(corr.T_K==t)&(corr.source==src)]
                    a = g.set_index("pair").loc[PAIRS,PAIRS].to_numpy()
                    im = ax.imshow(a,vmin=-1,vmax=1,cmap=cmap,aspect="auto")
                    ax.set_xticks(range(6),PAIRS)
                    ax.set_yticks(range(6),PAIRS)
                    ax.set_title(f"{STYLE[src][-1]}   ·   {t:g} K")
                    for (i,j),v in np.ndenumerate(a):
                        ax.text(j,i,"N/A" if np.isnan(v) else f"{v:.2f}",
                                ha="center",va="center",color="white" if abs(v)>.65 else "#15212e")
            fig.colorbar(im,ax=axes.ravel().tolist(),label="Pearson r",shrink=.7)
            save(fig,folder,f"correlation_{region}_{start//3+1}",dpi)


def draw(ax,x,y,src):
    color,marker,ls,label = STYLE[src]
    ax.plot(x,y,color=color,marker=marker,ls=ls,label=label,lw=1.7,ms=5,mfc="white")
    ax.grid(alpha=.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_spectra(spectra,folder,dpi):
    for mode in MODES:
        unit = "V" if mode=="centered" else "dimensionless"
        for region,n in REGIONS.items():
            fig,axes = plt.subplots(3,3,figsize=(13,10),sharex=True,sharey=True)
            fig.subplots_adjust(top=.87,hspace=.36,wspace=.19,left=.09,right=.98,bottom=.1)
            fig.suptitle(f"Singular values   |   {mode}   ·   0.01–{n/100:.2f} mA",fontsize=16)
            sub = spectra[(spectra["mode"]==mode)&(spectra.region==region)]
            # 로그축에서 정확히 0인 특이값은 표시용 하한에만 배치한다. CSV 원값 유지.
            floor = max(sub.sigma.max()*1e-18,1e-30)
            for ax,t in zip(axes.flat,TEMPS):
                for src in SOURCES:
                    g = sub[(sub.T_K==t)&(sub.source==src)]
                    draw(ax,g.component,np.maximum(g.sigma,floor),src)
                ax.axvline(3.5,ls=":",lw=1,color=".5")
                ax.set(yscale="log",xticks=range(1,7),title=f"{t:g} K")
                ax.tick_params(labelbottom=True)
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",
                       bbox_to_anchor=(.5,.95),ncol=2,frameon=False)
            fig.supylabel(f"Singular value ({unit})")
            fig.supxlabel(f"Component index     ·     Display floor {floor:.2e}",fontsize=11)
            save(fig,folder,f"singular_spectrum_{mode}_{region}",dpi)


def plot_dimension(summary,folder,dpi):
    fig,axes = plt.subplots(2,2,figsize=(13,8.2),sharey=True)
    fig.subplots_adjust(top=.83,wspace=.16,hspace=.4,left=.08,right=.98,bottom=.09)
    fig.suptitle("Effective dimensionality   |   Participation ratio",fontsize=16)
    top = max(3.25,summary.D_eff.max()+.15)
    for row,mode in enumerate(MODES):
        for ax,(region,n) in zip(axes[row],REGIONS.items()):
            ax.axhline(3,color=".4",ls=":",label="Model upper bound")
            for src in SOURCES:
                g = summary[(summary["mode"]==mode)&(summary.region==region)&(summary.source==src)]
                draw(ax,g.T_K,g.D_eff,src)
            ax.set(title=f"{mode.capitalize()}   ·   0.01–{n/100:.2f} mA",
                   xticks=TEMPS,xlabel="Temperature (K)",ylim=(.9,top))
        axes[row,0].set_ylabel("Effective dimension")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    save(fig,folder,"effective_dimensionality",dpi)


def main(input_csv=HERE/"circuit_voltages.csv", output_dir=HERE, dpi=300):
    folder = Path(output_dir)
    figures = folder/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    frames = analyze(pd.read_csv(input_csv,encoding="utf-8-sig"))
    summary,spectra,corr,states = frames
    for name,df in zip(("dimensionality_metrics","singular_values","pearson_correlations","state_matrices"),frames):
        df.to_csv(folder/f"{name}.csv",index=False,encoding="utf-8-sig",na_rep="NaN")
    checks = summary[summary.source=="model"]
    bad = checks[checks["rank"]>3]
    print(f"모델 rank ≤ 3 확인 | {len(checks)-len(bad)}/{len(checks)} 조건")
    if not bad.empty:
        print("CHECK: CSV 정밀도, 열 정렬, 모델 전위차 관계를 확인하세요.")
        print(bad.to_string(index=False))
    print(summary.pivot(index="T_K",columns=["mode","region","source"],values="D_eff").round(4).to_string())
    plot_correlations(corr,figures,dpi)
    plot_spectra(spectra,figures,dpi)
    plot_dimension(summary,figures,dpi)
    print("저장 완료", folder)
    return frames


if __name__ == "__main__":
    main()
