"""STEP 1-2 | Plot the six effective resistance tables on their original current axis."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_resistance_data

# GPT 활용 기록 2026-12-06 | GPT 제안 후 사용자가 보낸 코드 작성 요청 원문
# 앞서 만든 data_loader.py의 load_resistance_data() 함수를 import해서 Ra부터 Rf까지의 유효저항 데이터를 시각화하려고 해.
#
# matplotlib의 subplots를 이용해서 2행 3열로 그래프를 구성하고, 각 subplot에 하나의 저항에 대한 2~6 K의 온도별 저항 변화를 나타내고 싶어.
#
# axes.flatten()과 for문을 이용해서 반복되는 코드를 줄이고, 모든 그래프에서 동일한 온도는 동일한 색상으로 표현하고 싶어. 온도가 낮을수록 빨간색, 높을수록 보라색이 되도록 rainbow 계열의 colormap을 사용해줘.
#
# x축은 Current (mA), y축은 Resistance (Ω)으로 설정하고, 데이터 보간이나 smoothing 없이 원본 데이터를 그대로 나타내줘. 그래프는 발표자료에도 사용할 수 있도록 고해상도 PNG와 PDF로 저장하는 기능을 추가하고 싶어.
#
# 이후에도 재사용할 수 있도록 별도의 Python 파일에 함수 형태로 구현해줘.

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "06_analysis" / "figures"


def plot_resistance(data=None, output_dir=OUTPUT_DIR, *, show=True, dpi=600):
    """검증된 표를 받아 그림과 축을 반환한다. output_dir=None이면 저장하지 않는다."""
    if data is None:
        data = load_resistance_data()

    # GPT 반영: 모든 패널이 같은 온도-색 대응을 사용하도록 반복문 밖에서 한 번 정한다.
    names = ["Ra", "Rb", "Rc", "Rd", "Re", "Rf"]
    temperatures = list(data["Ra"].columns[1:])
    colors = plt.get_cmap("rainbow_r")(np.linspace(0, 1, len(temperatures)))
    colors[:, :3] *= 0.82  # 흰 바탕에서 노랑과 청록의 대비를 높인다.

    # GPT 반영: 패널 순서는 포스터와 같게 고정하고 전류축만 공유한다.
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True)
    fig.subplots_adjust(left=.073, right=.98, bottom=.10, top=.85,
                        wspace=.29, hspace=.38)
    for ax, name in zip(axes.flatten(), names):
        table = data[name]
        for temp, color in zip(temperatures, colors):
            # GPT 반영: 원래 행 순서의 좌표만 점으로 표시한다. 보간 및 평활화 없음.
            ax.plot(table["I_mA"], table[temp], linestyle="none",
                    marker="o", markersize=2.2, markeredgewidth=0,
                    color=color, label=temp.replace("K", " K"))

        ax.set_title(f"$R_{{{name[1]}}}$", loc="left", fontsize=16, pad=5)
        ax.set_xlabel("Current (mA)", fontsize=11)
        ax.set_ylabel("Resistance (Ω)", fontsize=11)
        ax.tick_params(labelbottom=True, direction="in")
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.grid(alpha=.18, linewidth=.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .987),
               ncol=len(temperatures), frameon=False, markerscale=3,
               handletextpad=.25, columnspacing=1.3, fontsize=11)

    # GPT 반영: 창을 닫기 전에 고해상도 PNG와 벡터 PDF를 같은 폴더에 저장한다.
    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            path = folder / f"Ra_Rf_vs_current.{extension}"
            fig.savefig(path, dpi=dpi, facecolor="white")
            print(f"Saved: {path}")

    if show:
        plt.show()
    return fig, axes


if __name__ == "__main__":
    plot_resistance()
