"""STEP 4-1. 공통 입력과 상태 행렬 생성. readout 학습은 포함하지 않는다."""
# GPT 활용 기록 | GPT 제안 후 사용자가 실제 입력한 질문 원문
# 앞서 구현한 dynamic_circuit.py와 circuit.py를 이용해서 Reservoir Computing에 사용할 입력 신호와 State Matrix를 생성하고 싶어.
#
# numpy의 default_rng를 이용해서 -1부터 1까지 균일분포를 따르는 난수 입력 신호를 생성하고, random seed를 설정해서 같은 입력을 재현할 수 있도록 해줘.
#
# 생성한 입력 신호를 0.01~1.50 mA 범위의 전류로 선형 변환하고, 이후 전체 전류 범위에서도 사용할 수 있도록 최솟값과 최댓값을 매개변수로 설정하고 싶어.
#
# 계산 성능을 비교하기 위해 원본 입력 신호, 선형 완화 모델, 기존 정적 등가회로, 동적 등가회로의 네 가지 조건을 구성해줘.
#
# 선형 완화 모델은 동적 등가회로와 동일한 alpha = exp(-dt/tau)를 이용해서 이전 상태와 현재 입력의 가중합으로 계산해줘.
#
# 정적 및 동적 등가회로에서는 V12, V13, V14, V32, V24, V34를 열로 갖는 State Matrix를 생성해줘.
#
# 우선 온도는 2.5 K로 설정하고 dt/tau는 0.1, 0.5, 1, 2, 5, 10을 사용해줘. 모든 모델과 시간 조건에서 동일한 입력 신호를 사용하고 싶어.
#
# 초기 상태의 영향을 제거하기 위해 처음 500 step은 washout 구간으로 설정하고, 이후 5,000 step은 training, 1,000 step은 validation, 2,000 step은 test 데이터로 시간 순서를 유지하면서 분리해줘.
#
# 각 State Matrix의 데이터를 표준화할 때는 training 데이터에서 계산한 평균과 표준편차만 사용하고, validation과 test 데이터에도 동일한 값을 적용해서 데이터 누출을 방지해줘.
#
# 각 모델의 State Matrix 크기, 수치적 rank, 결측값과 무한대 값 존재 여부를 검증하고, 입력 신호와 출력 전압의 일부 구간을 matplotlib으로 시각화해줘.
#
# 이후 Memory Capacity 및 비선형 시계열 예측에 재사용할 수 있도록 함수 형태로 구성하고 파일명은 reservoir.py로 해줘. 이번 단계에서는 아직 readout 학습을 진행하지 않아도 돼.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from circuit import solve_circuit
from dynamic_circuit import simulate_dynamic_circuit

PAIRS = ["V12", "V13", "V14", "V32", "V24", "V34"]
RATIOS = (0.1, 0.5, 1., 2., 5., 10.)
SPLITS = ("train", "validation", "test")
OUT = Path(__file__).resolve().parents[1] / "06_analysis" / "reservoir"


def generate_input(n, seed=42, i_min=0.01, i_max=1.50):
    """u는 무차원, 전류는 mA. 외삽이나 clipping을 하지 않는다."""
    if not 0.01 <= i_min < i_max <= 3.0:
        raise ValueError("0.01 <= i_min < i_max <= 3.00 mA 필요")
    u = np.random.default_rng(seed).uniform(-1., 1., size=n)
    return u, i_min + (u + 1.) * 0.5 * (i_max - i_min)


def linear_relaxation(u, q):
    """GPT 반영: alpha=exp(-q), 초기 상태는 첫 입력. 출력은 무차원."""
    if not np.isfinite(q) or q <= 0:
        raise ValueError("dt/tau는 유한한 양수여야 합니다.")
    weight = -np.expm1(-q)  # 1-alpha
    y = np.empty(len(u), dtype=float)
    old = u[0]
    for i, value in enumerate(u):
        old += weight * (value - old)
        y[i] = old
    return y


def standardize(x, train_mask):
    """학습 구간에만 fit. 상수 열은 0으로 중심화하고 나눗셈에는 1을 사용한다."""
    train = x[train_mask]
    mean, std = train.mean(axis=0), train.std(axis=0, ddof=0)
    fixed = np.ptp(train, axis=0) == 0
    mean[fixed], std[fixed] = train[0, fixed], 0.
    return (x - mean) / np.where(fixed, 1., std), mean, std


def build_reservoir(temperature_K=2.5, ratios=RATIOS, seed=42,
                    i_min=0.01, i_max=1.50, washout=500, train=5000,
                    validation=1000, test=2000):
    """공통 입력과 4종 상태를 반환한다. 각 상태의 raw, z는 washout 제외.
    예: result['states']['D_q0.1']['z']['train']은 (train, 6) 배열.
    input에는 지연 표적 정렬용 washout 구간도 보존한다. step은 1부터 시작한다.
    """
    sizes = (washout, train, validation, test)
    if any(not isinstance(n, (int, np.integer)) for n in sizes) or washout < 0 or min(sizes[1:]) < 1:
        raise ValueError("washout은 0 이상, 나머지 길이는 양의 정수여야 합니다.")
    ratios = tuple(float(q) for q in ratios)
    if not ratios or len(set(ratios)) != len(ratios) or any(not np.isfinite(q) or q <= 0 for q in ratios):
        raise ValueError("서로 다른 유한한 양수 q가 필요합니다.")
    # GPT 반영: 입력은 단 한 번 생성한다. 분할 경계에서 상태를 재설정하지 않는다.
    n = sum(sizes)
    u, current = generate_input(n, seed, i_min, i_max)
    labels = np.repeat(("washout", *SPLITS), sizes)
    inputs = pd.DataFrame(dict(step=np.arange(1, n+1), split=labels, u=u, I_mA=current))
    states, reports = {}, []

    def register(name, x, columns, q=None):
        x = np.asarray(x, dtype=float)
        if x.shape != (n, len(columns)) or not np.isfinite(x).all():
            raise ValueError(f"{name}: shape={x.shape}, NaN={np.isnan(x).sum()}, Inf={np.isinf(x).sum()}")
        z, mean, std = standardize(x, labels == "train")
        if not np.isfinite(z).all():
            raise ValueError(f"{name}: 표준화 결과에 NaN/Inf 발생")
        entry = dict(columns=columns, mean=mean, std=std, raw={}, z={}, q=q)
        for part, count in zip(SPLITS, sizes[1:]):
            mask = labels == part
            raw, scaled = x[mask], z[mask]
            entry["raw"][part], entry["z"][part] = raw, scaled
            # 회로 전압은 네 전위의 차이이므로 선형 rank 상한이 3이다.
            # 표준화 및 반올림 영향을 고려해 판정에는 상대 허용오차를 명시한다.
            ranks = []
            for a in (raw, scaled):
                s = np.linalg.svd(a, compute_uv=False)
                ranks.append(int(np.sum(s > 1e-12*s[0])))
            bound = 3 if columns == PAIRS else 1
            ok = raw.shape == (count, len(columns)) and max(ranks) <= bound
            reports.append(dict(model=name, dt_over_tau=q, split=part, rows=len(raw),
                                cols=raw.shape[1], rank_raw=ranks[0], rank_z=ranks[1],
                                rank_limit=bound, nan_count=int(np.isnan(raw).sum()),
                                inf_count=int(np.isinf(raw).sum()), constant_train=int((std==0).sum()),
                                passed=ok))
        states[name] = entry

    # GPT 반영: A와 C는 q에 의존하지 않으므로 공통으로 한 번만 생성한다.
    register("A", u[:, None], ["u"])
    static = solve_circuit(current, temperature_K)
    register("C", np.column_stack([static[k] for k in PAIRS]), PAIRS)
    for q in ratios:
        register(f"B_q{q}", linear_relaxation(u, q)[:, None], ["filtered_u"], q)
        dynamic = simulate_dynamic_circuit(current, temperature_K, q,
                                          initial_current_mA=current[0], relaxation=True)
        np.testing.assert_array_equal(dynamic["I_mA"].to_numpy(), current)
        np.testing.assert_array_equal(dynamic["step"].to_numpy(), inputs.step.to_numpy())
        register(f"D_q{q}", dynamic[PAIRS].to_numpy(), PAIRS, q)
    config = dict(temperature_K=temperature_K, ratios=ratios, seed=seed, i_min=i_min,
                  i_max=i_max, washout=washout, train=train, validation=validation, test=test)
    return dict(input=inputs, states=states, metrics=pd.DataFrame(reports), config=config)


def plot_states(result, folder, samples=100):
    """첫 학습 구간의 동일한 step에서 C와 각 D를 비교한다. 저장값은 V, 표시만 mV."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data, states, cfg = result["input"], result["states"], result["config"]
    view = data[data.split == "train"].iloc[:samples]
    x = view.step.to_numpy()
    for q in cfg["ratios"]:
        fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True, layout="constrained")
        fig.suptitle(f"Reservoir response   |   {cfg['temperature_K']:g} K   ·   Δt/τ = {q:g}")
        axes[0].plot(x, view.I_mA, color="#263951")
        axes[0].set_ylabel("Current (mA)")
        axes[1].plot(x, view.u, color="0.65", label="A  Input")
        axes[1].plot(x, states[f"B_q{q}"]["raw"]["train"][:len(x),0],
                     color="#087c82", label="B  Linear relaxation")
        axes[1].set_ylabel("State (a.u.)")
        axes[1].legend(ncol=2, loc="upper right", fontsize=8)
        # 각 전압을 별도 축에 그려 작은 부호 반전도 확인할 수 있게 한다.
        for ax in axes[2:]:
            ax.remove()
        grid = axes[0].get_gridspec()
        for j, key in enumerate(PAIRS):
            if j % 2 == 0:
                sub = grid[2+j//2].subgridspec(1, 2)
            ax = fig.add_subplot(sub[j%2])
            for name, color, ls, label in [("C", "#d56432", "--", "C  Static"),
                                           (f"D_q{q}", "#156787", "-", "D  Dynamic")]:
                ax.plot(x, states[name]["raw"]["train"][:len(x), j]*1000,
                        color=color, ls=ls, lw=1.3, label=label)
            ax.set_ylabel(key+" (mV)")
            ax.grid(alpha=.2)
            if j == 0:
                ax.legend(ncol=2, fontsize=8)
            if j >= 4:
                ax.set_xlabel("Step n")
        axes[1].tick_params(labelbottom=True)
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"response_q{q}.{ext}", dpi=300)
        plt.close(fig)


def save_results(result, folder=OUT):
    """입력과 진단은 CSV, 상태 행렬과 학습 통계는 무손실 NPZ로 저장한다."""
    import json
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result["input"].to_csv(folder/"inputs.csv", index=False, encoding="utf-8-sig")
    result["metrics"].to_csv(folder/"state_metrics.csv", index=False, encoding="utf-8-sig")
    (folder/"config.json").write_text(json.dumps(result["config"], indent=2), encoding="utf-8")
    arrays = {}
    for name, entry in result["states"].items():
        for key in ("columns", "mean", "std"):
            arrays[f"{name}_{key}"] = entry[key]
        for kind in ("raw", "z"):
            for part in SPLITS:
                arrays[f"{name}_{kind}_{part}"] = entry[kind][part]
    np.savez_compressed(folder/"states.npz", **arrays)
    if not result["metrics"].passed.all():
        raise ValueError("크기 또는 rank 검사 실패. state_metrics.csv를 확인하세요.")
    plot_states(result, folder/"figures")


if __name__ == "__main__":
    result = build_reservoir()
    save_results(result)
    print(result["metrics"].query("split == 'train'").to_string(index=False))
    print(f"검증 통과 | {len(result['states'])}개 상태 구성 × 3개 구간 | {OUT}")
