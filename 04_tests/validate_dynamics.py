"""STEP 3-3. 공통 완화 모델의 수치 검증. 실제 소자의 시간상수를 추정하지 않는다."""
# GPT 활용 기록 | GPT 제안 후 실제 사용자 질문 원문
# 앞서 구현한 dynamic_circuit.py의 simulate_dynamic_circuit() 함수를 이용해서 동적 등가회로의 시간 응답과 fading memory 특성을 검증하고 싶어.
#
# 우선 numpy의 repeat를 이용해서 0.2 mA, 1.2 mA, 0.6 mA가 각각 100 step 동안 유지되는 계단형 입력 전류를 생성해줘.
#
# 온도는 2.5 K로 설정하고, dt/tau를 0.1, 0.5, 1, 2, 5, 10으로 변화시키면서 각 조건에 대한 동적 응답을 계산하고 싶어.
#
# matplotlib을 이용해서 입력 전류, Ra~Rf의 시간 변화, 6개 전극쌍의 출력 전압을 시각화하고, relaxation을 적용하지 않은 기존 정적 모델과 비교해줘.
#
# 추가로 초기 전류를 각각 0.2 mA와 1.4 mA로 설정한 두 시스템에 동일한 0.8 mA 전류를 300 step 동안 입력해서 초기 상태의 영향이 시간이 지나면서 감소하는지 확인하고 싶어.
#
# numpy.linalg.norm을 이용해 두 시스템 사이의 저항 상태 거리와 출력 전압 거리를 각각 계산해줘.
#
# 저항 상태 거리는 초기 거리로 정규화한 후 이론값인 exp(-n × dt/tau)와 비교하고, 최대 절대오차를 계산해줘. 이때 초기 상태인 n=0도 포함해줘.
#
# 출력 전압 거리는 이론적인 지수함수와의 일치를 가정하지 않고 별도로 수렴 여부를 확인해줘.
#
# 선형 축과 로그 축을 이용해서 상태 거리의 감소를 시각화하고, 정적 모델에서는 초기 전류에 관계없이 동일한 출력이 나타나는지도 검증해줘.
#
# 계산 결과는 pandas DataFrame으로 정리해서 CSV로 저장하고, 모든 그래프는 고해상도 PNG와 PDF로 저장해줘.
#
# 기존 dynamic_circuit.py를 수정하지 않고 04_tests 폴더에 validate_dynamics.py라는 별도의 파일로 함수 형태로 구현해줘.

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "03_model"))
from dynamic_circuit import simulate_dynamic_circuit
from resistance import get_all_resistances
from circuit import (calculate_branch_currents, calculate_node_voltages,
                     calculate_pair_voltages)

R = list("R" + k for k in "abcdef")
V = ["V12", "V13", "V14", "V32", "V24", "V34"]
Q = (0.1, 0.5, 1., 2., 5., 10.)
COLORS = dict(zip(Q, plt.cm.rainbow_r(np.linspace(0, 1, len(Q)))))
T = 2.5
PREP = (0.2, 1.4)
COMMON = 0.8
# 수치 검증 허용오차. 계측기 분해능과는 무관하다.
R_TOL = 1e-10  # 무차원
V_TOL = 1e-12  # V


def step_response():
    """GPT 반영: 같은 입력에 동적 조건 6개와 정적 기준선을 적용한다."""
    current = np.repeat([0.2, 1.2, 0.6], 100)
    rows = []
    for q in Q:
        for active in (True, False):
            rows.append(simulate_dynamic_circuit(
                current, T, q, initial_current_mA=current[0], relaxation=active))
    return pd.concat(rows, ignore_index=True)


def initial_state(prep):
    """n=0+의 저항은 준비 상태 그대로, 전압은 공통 전류를 인가한 직후 값."""
    r = get_all_resistances(prep, T)
    it, ib = calculate_branch_currents(COMMON, r)
    v = calculate_pair_voltages(calculate_node_voltages(it, ib, r))
    return pd.DataFrame([{**r, **v}])


def memory_test(q):
    """두 준비 상태에서 출발한 궤적과 거리, 요약 통계를 반환한다."""
    current = np.full(300, COMMON)
    n = np.arange(301)
    data = pd.DataFrame(dict(step=n, T_K=T, dt_over_tau=q, t_over_tau=n*q,
                             I_mA=COMMON, prep_A_mA=PREP[0], prep_B_mA=PREP[1]))
    paths, static = [], []
    for label, prep in zip(("A", "B"), PREP):
        dyn = simulate_dynamic_circuit(current, T, q, initial_current_mA=prep)
        # GPT 반영: simulate_dynamic_circuit의 첫 행은 n=1이다.
        path = pd.concat([initial_state(prep), dyn[R+V]], ignore_index=True)
        paths.append(path)
        data = pd.concat([data, path.add_prefix(label+"_")], axis=1)
        base = simulate_dynamic_circuit(current, T, q, initial_current_mA=prep,
                                        relaxation=False)
        static.append(base[V].to_numpy())
    delta = paths[0] - paths[1]
    dr = np.linalg.norm(delta[R].to_numpy(), axis=1)
    dv = np.linalg.norm(delta[V].to_numpy(), axis=1)
    if not np.isfinite(dr[0]) or dr[0] <= 0:
        raise ValueError("두 준비 상태의 초기 저항 거리가 유효하지 않습니다.")
    # GPT 반영: 저항에만 해석적 지수 감쇠를 적용한다.
    norm = dr / dr[0]
    theory = np.exp(-n*q)
    err = np.abs(norm - theory)
    static_gap = np.max(np.abs(static[0] - static[1]), axis=1)
    data = data.assign(D_R_ohm=dr, D_R_norm=norm, theory=theory,
                       abs_error=err, D_V_V=dv,
                       static_max_gap_V=np.r_[np.nan, static_gap])
    # 정적 비교는 실제 입력 구간 n=1..300만 해당한다.
    if not all(np.isfinite(x).all() for x in (norm, dv, static_gap)):
        raise ValueError(f"q={q}: 비유한 값이 있습니다.")
    tail = dv[-10:].max()
    summary = dict(T_K=T, dt_over_tau=q, D_R0_ohm=dr[0],
                   max_abs_error=err.max(), D_R_norm_final=norm[-1],
                   D_V0_V=dv[0], D_V_final_V=dv[-1], tail10_max_V=tail,
                   static_max_gap_V=static_gap.max(),
                   resistance_ok=err.max() <= R_TOL,
                   voltage_ok=tail <= V_TOL, static_ok=static_gap.max() <= V_TOL)
    return data, summary


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def legend(fig, extra):
    handles = [Line2D([], [], color=c, label=f"{q:g}") for q, c in COLORS.items()]
    handles.append(Line2D([], [], color="0.15", ls="--", label=extra))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .952),
               ncol=7, frameon=False, title="Δt / τ")


def plot_response(df, keys, folder):
    """상단은 입력 전류, 아래 여섯 패널은 정적·동적 응답."""
    voltage = keys == V
    scale, unit = (1000, "Voltage (mV)") if voltage else (1, "Resistance (Ω)")
    fig = plt.figure(figsize=(14, 8.5))
    grid = fig.add_gridspec(3, 3, height_ratios=[.4, 1, 1], top=.83,
                            bottom=.09, hspace=.48, wspace=.29)
    fig.suptitle(f"Step response   |   {T:g} K", fontsize=17)
    legend(fig, "Static")
    base = df[(~df.relaxation) & (df.dt_over_tau == Q[0])]
    ax = fig.add_subplot(grid[0, :])
    ax.step(base.step, base.I_mA, where="post", color="0.2")
    ax.set(ylabel="Input (mA)", xlim=(1, 300), ylim=(0, 1.4))
    for j, key in enumerate(keys):
        ax = fig.add_subplot(grid[1+j//3, j%3])
        for q, c in COLORS.items():
            d = df[df.relaxation & (df.dt_over_tau == q)]
            ax.plot(d.step, d[key]*scale, color=c, lw=1.5)
        ax.step(base.step, base[key]*scale, where="post", ls="--", color="0.15", lw=1)
        ax.set(title=key, xlim=(1, 300), ylabel=unit)
        if j >= 3:
            ax.set_xlabel("Step n")
        ax.grid(alpha=.2)
    save(fig, folder, "step_voltage" if voltage else "step_resistance")


def plot_memory(df, folder):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(top=.81, hspace=.38, wspace=.25)
    fig.suptitle(f"Initial-state convergence   |   {T:g} K, {COMMON:g} mA", fontsize=16)
    legend(fig, "Theory (R only)")
    for col, (key, label, scale) in enumerate([
            ("D_R_norm", "Normalized resistance distance", 1),
            ("D_V_V", "Voltage distance (mV)", 1000)]):
        for row in range(2):
            ax = axes[row, col]
            for q, c in COLORS.items():
                d = df[df.dt_over_tau == q]
                y = d[key]*scale
                # 로그축의 0은 표시하지 않고 CSV에는 그대로 보존한다.
                ax.plot(d.step, y.where(y > 0) if row else y, color=c,
                        marker=".", ms=3, lw=1.5)
                if col == 0:
                    ax.plot(d.step, d.theory.where(d.theory >= 1e-16) if row else d.theory,
                            "--", color="0.15", lw=.8)
            if row:
                ax.set_yscale("log")
                ax.set_ylim(bottom=1e-16 if col == 0 else 1e-17)
                ax.set_xlim(0, 300)
            else:
                ax.set_xlim(0, 50)
            ax.set(xlabel="Step n", ylabel=label,
                   title="Log scale · positive values" if row else "Linear scale · first 50 steps")
            ax.grid(alpha=.2)
    save(fig, folder, "initial_state_convergence")


def main(output=None):
    folder = Path(output) if output is not None else ROOT / "06_analysis" / "dynamics"
    folder.mkdir(parents=True, exist_ok=True)
    steps = step_response()
    frames, rows = zip(*(memory_test(q) for q in Q))
    distances = pd.concat(frames, ignore_index=True)
    metrics = pd.DataFrame(rows)
    for name, frame in (("step_response", steps), ("memory_distances", distances),
                        ("dynamics_metrics", metrics)):
        frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    for keys in (R, V):
        plot_response(steps, keys, folder / "figures")
    plot_memory(distances, folder / "figures")
    print(folder)
    print(metrics.to_string(index=False))
    if not metrics[["resistance_ok", "voltage_ok", "static_ok"]].to_numpy().all():
        raise AssertionError("검증 기준 미충족. dynamics_metrics.csv를 확인하세요.")
    print("검증 통과 | 6개 조건 | 저항 완화 해 · 전압 수렴 · 정적 초기 상태 독립성")
    return steps, distances, metrics


if __name__ == "__main__":
    main()
