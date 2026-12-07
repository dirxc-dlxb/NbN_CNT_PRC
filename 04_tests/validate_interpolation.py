& 'C:\Users\user\Desktop\[Personal]\[EWHA]\[8학기]\[전산물리학]\.venv\Scripts\python.exe' 'C:\Users\user\Desktop\[Personal]\[EWHA]\[8학기]\[전산물리학]\NbN_CNT_PRC\04_tests\validate_interpolation.py'"""STEP 1-4B | 04_tests에서 실행. 전류 mA, 유효저항 Ω, NRMSE %."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_model"))
from data_loader import load_resistance_data, NAMES

# GPT 활용 기록 | GPT 제안 후 사용자가 보낸 질문 원문
# 앞서 구현한 resistance.py에서 선형 보간 함수가 원본 데이터 지점의 저항값을 정확하게 반환하는 것을 확인했어. 이번에는 측정 지점 사이에서의 보간 정확도를 정량적으로 평가하고 싶어.
#
# data_loader.py를 이용해서 원본 데이터를 불러온 후, numpy의 slicing을 이용해서 데이터를 한 점씩 건너뛰며 선택하고, 선택되지 않은 지점의 저항값을 np.interp로 예측해서 실제 값과 비교하려고 해. 외삽이 발생하지 않도록 양 끝점은 항상 보간에 사용하도록 해줘.
#
# Ra부터 Rf까지 모든 온도 조건에 대해 MAE, RMSE, NRMSE, Maximum Absolute Error를 계산하고, 최대 오차가 발생하는 전류도 함께 기록하고 싶어. NRMSE는 각 원본 저항 곡선의 최댓값과 최솟값의 차이로 정규화해줘.
#
# 계산 결과는 pandas DataFrame으로 정리해서 CSV 파일로 저장하고, matplotlib을 이용해 전류에 따른 절대오차 그래프와 원본 데이터 및 보간 결과 비교 그래프를 각각 2행 3열로 시각화해줘. 기존 그래프와 동일한 온도별 색상을 사용하고 싶어.
#
# 기존 resistance.py의 전체 데이터를 그대로 호출하면 검증 대상 데이터까지 보간에 포함되므로, 검증용으로 선택한 데이터만 사용하도록 별도의 validate_interpolation.py 파일로 구현해줘.


def split_points(n):
    """True는 보간에 쓰는 점, False는 검증점이다."""
    if n < 3:
        raise ValueError("양 끝점과 검증점을 포함하려면 최소 세 점이 필요합니다.")
    # GPT 반영: 0, 2, 4, ... 행을 고르고 마지막 행은 인덱스 홀짝과 무관하게 포함.
    keep = np.zeros(n, dtype=bool)
    keep[::2] = True
    keep[-1] = True
    return keep


def evaluate_curve(x, y, keep):
    # GPT 반영: 전체 표를 사용하는 resistance.py 대신 보간용 좌표만 전달한다.
    test = ~keep
    predicted = np.interp(x[test], x[keep], y[keep])
    error = np.abs(predicted - y[test])
    rmse = np.sqrt(np.mean(error ** 2))
    # GPT 반영: 검증점에서만 오차를 집계하고 분모는 원본 전체의 저항 범위로 정한다.
    span = np.ptp(y)
    peak = np.argmax(error)  # 동률이면 전류가 가장 작은 검증점
    metrics = dict(n_fit=int(keep.sum()), n_test=int(test.sum()),
                   MAE_ohm=error.mean(), RMSE_ohm=rmse,
                   NRMSE_pct=100 * rmse / span if span > 0 else np.nan,
                   MaxAE_ohm=error[peak], I_at_MaxAE_mA=x[test][peak])
    return metrics, predicted, error


def validate(data=None, output_dir=ROOT / "06_analysis", *, show=True, dpi=300):
    """검증 결과를 CSV와 그림 두 장으로 저장하고 DataFrame을 반환한다."""
    if data is None:
        data = load_resistance_data()
    folder = Path(output_dir)
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    x = data["Ra"]["I_mA"].to_numpy(dtype=float)
    keep = split_points(len(x))
    test = ~keep
    temps = list(data["Ra"].columns[1:])
    # GPT 반영: plot_resistance.py와 동일한 온도별 색상 및 밝기.
    colors = plt.get_cmap("rainbow_r")(np.linspace(0, 1, len(temps)))
    colors[:, :3] *= 0.82
    fig_e, axes_e = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    fig_c, axes_c = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    rows = []
    for name, ae, ac in zip(NAMES, axes_e.flatten(), axes_c.flatten()):
        for temp, color in zip(temps, colors):
            y = data[name][temp].to_numpy(dtype=float)
            metrics, predicted, error = evaluate_curve(x, y, keep)
            rows.append(dict(resistor=name, T_K=float(temp[:-1]), **metrics))
            ae.plot(x[test], error, ".-", color=color, lw=.75, ms=3)
            # GPT 반영: 실선은 보간에 쓴 점만 연결한다. 원은 제외한 실제 값, x는 예측값이다.
            ac.plot(x[keep], y[keep], color=color, lw=1.1)
            ac.plot(x[test], y[test], "o", color=color, ms=3.6, mfc="none", mew=.65)
            ac.plot(x[test], predicted, "x", color=color, ms=2.3, mew=.6)
        for ax, label in [(ae, "Absolute error (Ω)"), (ac, "Resistance (Ω)")]:
            ax.set_title(f"$R_{{{name[1]}}}$", loc="left", fontsize=15)
            ax.set(xlabel="Current (mA)", ylabel=label)
            ax.tick_params(labelbottom=True)
            ax.grid(alpha=.18)
            ax.set_ylim(bottom=0)

    result = pd.DataFrame(rows)
    csv_path = folder / "interpolation_metrics.csv"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig", na_rep="NaN")
    print(csv_path)
    legend = [Line2D([], [], color=c, lw=2.5, label=t.replace("K", " K"))
              for t, c in zip(temps, colors)]
    styles = [Line2D([], [], color="0.2", label="Linear interpolation"),
              Line2D([], [], color="0.2", ls="none", marker="o", mfc="none", label="Held-out original"),
              Line2D([], [], color="0.2", ls="none", marker="x", label="Prediction")]
    fig_c.legend(handles=styles, ncol=3, loc="upper center",
                 bbox_to_anchor=(.5, .945), frameon=False)
    for fig, suffix in [(fig_e, "error"), (fig_c, "comparison")]:
        fig.legend(handles=legend, ncol=len(temps), loc="upper center", frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .935 if fig is fig_e else .88), h_pad=1.5)
        path = figures / f"interpolation_{suffix}.png"
        fig.savefig(path, dpi=dpi, facecolor="white")
        print(path)
    if show:
        plt.show()
    else:
        plt.close(fig_e)
        plt.close(fig_c)
    return result


if __name__ == "__main__":
    df = validate(show=False)
    print(f"검증 완료 | {len(df)}개 곡선 | 곡선당 보간 {df.n_fit.iloc[0]}점, 검증 {df.n_test.iloc[0]}점")
    print("NRMSE 상위 5개 (%)")
    print(df.nlargest(5, "NRMSE_pct").to_string(index=False))
