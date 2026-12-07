"""STEP 1-6B | 0 T 양의 증가 스윕에서 정적 등가회로의 전압 재구성 평가."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_model"))
from experimental_loader import load_experimental_data
from circuit import solve_circuit
from resistance import TEMPERATURES

# GPT 활용 기록 | 2026-12-07 | GPT 제안 후 사용자가 보낸 질문 원문
# 앞서 구현한 experimental_loader.py와 circuit.py를 이용해서 기존 실험 데이터와 등가회로를 통해 계산한 전압을 비교하고 싶어.
#
# load_experimental_data()로 실험 데이터를 불러오고, 실험 데이터의 전류축을 그대로 solve_circuit()에 입력해서 2~6 K의 모든 온도 조건에서 V12, V13, V14, V32, V24, V34를 계산해줘.
#
# 각 전극쌍과 온도 조건에 대해 실험값과 계산값의 차이를 구하고, MAE, RMSE, NRMSE, Maximum Absolute Error를 계산해서 pandas DataFrame과 CSV 파일로 정리하고 싶어.
#
# 전체 전류 범위인 0.01~3.00 mA와 전압 부호 반전을 주로 관찰했던 0.01~1.50 mA 구간의 오차를 각각 계산해줘. NRMSE는 각 비교 구간에서 실험 전압의 최댓값과 최솟값의 차이로 정규화해줘.
#
# matplotlib을 이용해서 2행 3열의 subplot에 각 전극쌍을 배치하고, 실험값은 점으로, 계산값은 실선으로 표시해줘. 기존과 동일한 온도별 색상을 사용하고 전체 전류 범위 그래프, 저전류 영역 확대 그래프, residual 그래프를 각각 생성해줘.
#
# 추가로 온도와 전극쌍에 따른 NRMSE를 heatmap으로 시각화하고, 모든 그래프는 PNG와 PDF로 저장해줘. 프로그램은 validate_circuit.py라는 별도의 파일로 구현하고 싶어.

PAIRS = ("12", "13", "14", "32", "24", "34")
RANGES = {"full": 3.00, "low": 1.50}


def metrics(x, measured, residual):
    # GPT 반영: 잘라낸 구간의 실험값으로만 범위를 정한다. 일정한 전압은 정규화 불가.
    span = np.ptp(measured)
    rmse = np.sqrt(np.mean(residual**2))
    peak = np.argmax(np.abs(residual))
    return dict(n=len(x), MAE_V=np.mean(np.abs(residual)), RMSE_V=rmse,
                NRMSE_pct=100*rmse/span if span > 0 else np.nan,
                MaxAE_V=abs(residual[peak]), I_at_MaxAE_mA=x[peak], Exp_span_V=span)


def compare(data):
    """구간별 오차 표와 전류점별 전압 표를 반환한다."""
    if "32" not in data:
        raise ValueError("loader_V32.zip의 experimental_loader.py를 03_model에 적용하세요.")
    x = data["12"]["I_mA"].to_numpy(dtype=float)
    if x.size != 300 or not np.allclose(x, np.arange(1,301)/100, atol=1e-9, rtol=0):
        raise ValueError("0.01~3.00 mA의 전류축을 확인하세요.")
    for p in PAIRS:
        if not np.array_equal(data[p]["I_mA"].to_numpy(), x):
            raise ValueError(f"V{p} 전류축 불일치")
    rows, curves = [], []
    for t in TEMPERATURES:
        # GPT 반영: 별도 전류축 생성이나 재보간 없이 실험 좌표를 그대로 입력한다.
        model = solve_circuit(x, t)
        for p in PAIRS:
            key = "V" + p
            y = data[p][f"{t:g}K"].to_numpy(dtype=float)
            z = np.asarray(model[key], dtype=float)
            if z.shape != x.shape or not np.isfinite([y, z]).all():
                raise ValueError(f"{key}, {t:g} K 전압 배열 확인 필요")
            # V32는 로더에서 이미 올바른 방향으로 반환한다. 잔차는 실험값 - 계산값이다.
            r = y - z
            curves.append(pd.DataFrame(dict(pair=key, T_K=t, I_mA=x, Exp_V=y,
                                             Model_V=z, Residual_V=r)))
            for region, limit in RANGES.items():
                mask = x <= limit + 1e-9  # 상한점의 부동소수점 반올림 허용
                rows.append(dict(pair=key, T_K=t, region=region, I_min_mA=x[0],
                                 I_max_mA=limit, **metrics(x[mask], y[mask], r[mask])))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def save(fig, folder, stem, dpi):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=dpi, facecolor="white",
                    bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def plot_curves(points, folder, mode, dpi):
    # GPT 반영: 기존 plot_resistance.py의 온도별 색상과 밝기 유지.
    colors = plt.get_cmap("rainbow_r")(np.linspace(0, 1, len(TEMPERATURES)))
    colors[:, :3] *= .82
    residual = mode == "residual"
    limit = 1.5 if mode == "low" else 3.0
    title = {"full":"Measured and reconstructed voltage   |   0.01–3.00 mA",
             "low":"Low-current response   |   0.01–1.50 mA",
             "residual":"Voltage residual   |   Measured − model"}[mode]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.suptitle(title, y=.985, fontsize=16)
    fig.subplots_adjust(left=.075, right=.984, bottom=.085, top=.81, wspace=.32, hspace=.38)
    groups = points.groupby(["pair", "T_K"])
    for ax, p in zip(axes.flatten(), PAIRS):
        ax.axhline(0, color="#657080", lw=.85, ls="--", zorder=1)
        for t, color in zip(TEMPERATURES, colors):
            frame = groups.get_group(("V"+p, t))
            frame = frame[frame.I_mA <= limit+1e-9]
            x = frame.I_mA
            if residual:
                ax.plot(x, frame.Residual_V*1000, color=color, lw=1.1)
            else:
                ax.plot(x, frame.Model_V*1000, color=color, lw=1.15)
                ax.plot(x, frame.Exp_V*1000, "o", ms=2.7, color=color,
                        mfc="none", mew=.65, alpha=.8, zorder=3)
        ax.set_title(f"$V_{{{p}}}$", loc="left", fontsize=14)
        ax.set(xlim=(0,limit+.01), xlabel="Current (mA)",
               ylabel="Residual (mV)" if residual else "Voltage (mV)")
        ax.grid(alpha=.17)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    temp_handles = [Line2D([], [], color=c, lw=2.6, label=f"{t:g} K")
                    for t,c in zip(TEMPERATURES,colors)]
    fig.legend(handles=temp_handles, ncol=9, loc="upper center",
               bbox_to_anchor=(.5,.95), frameon=False)
    if not residual:
        handles = [Line2D([],[],ls="none",marker="o",mfc="none",color=".2",label="Measured"),
                   Line2D([],[],color=".2",label="Model")]
        fig.legend(handles=handles, ncol=2, loc="upper center",
                   bbox_to_anchor=(.5,.91), frameon=False)
    save(fig, folder, "circuit_"+mode, dpi)


def plot_heatmap(summary, folder, dpi):
    # 두 구간에 공통 색상 범위를 적용하고 셀마다 실제 NRMSE(%)를 표시한다.
    fig, axes = plt.subplots(1,2,figsize=(13,6.5),constrained_layout=True)
    fig.suptitle("Reconstruction error   |   NRMSE (%)", fontsize=16)
    valid = summary.NRMSE_pct.dropna()
    high = valid.max() if len(valid) and valid.max() > 0 else 1.0
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e2e6eb")
    for ax,(region,limit) in zip(axes,RANGES.items()):
        table = summary[summary.region==region].pivot(index="T_K",columns="pair",values="NRMSE_pct")
        table = table.loc[list(TEMPERATURES), ["V"+p for p in PAIRS]]
        image = ax.imshow(table.to_numpy(), cmap=cmap, vmin=0, vmax=high, aspect="auto")
        ax.set_xticks(range(6), table.columns)
        ax.set_yticks(range(len(TEMPERATURES)), [f"{t:g}" for t in TEMPERATURES])
        ax.set(title=f"0.01–{limit:.2f} mA",ylabel="Temperature (K)")
        for (i,j),v in np.ndenumerate(table.to_numpy()):
            label = "N/A" if np.isnan(v) else f"{v:.3g}"
            ax.text(j,i,label,ha="center",va="center",
                    color="white" if v < .53*high else "black",fontsize=9)
    fig.colorbar(image,ax=axes,label="NRMSE (%)",shrink=.85)
    save(fig,folder,"circuit_nrmse",dpi)


def validate_circuit(output_dir=ROOT/"06_analysis", dpi=300):
    """두 DataFrame을 저장하고 (오차 요약, 전류점별 전압)을 반환한다."""
    summary, points = compare(load_experimental_data())
    folder = Path(output_dir)
    figures = folder/"figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name, frame in [("circuit_metrics",summary),("circuit_voltages",points)]:
        frame.to_csv(folder/f"{name}.csv", index=False, encoding="utf-8-sig", na_rep="NaN")
    for mode in ("full","low","residual"):
        plot_curves(points,figures,mode,dpi)
    plot_heatmap(summary,figures,dpi)
    print(f"계산 완료 | 요약 {len(summary)}행 | 전압 {len(points)}행 | {folder}")
    for region in RANGES:
        print(region, "NRMSE (%)")
        print(summary[summary.region==region].pivot(index="T_K",columns="pair",
              values="NRMSE_pct").round(4).to_string())
    return summary, points


if __name__ == "__main__":
    validate_circuit()
