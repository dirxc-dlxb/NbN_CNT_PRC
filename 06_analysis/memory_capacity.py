"""STEP 4-2 | Linear memory capacity. Python 3.11, numpy, pandas, sklearn, matplotlib."""
# GPT 활용 기록 | GPT 제안 후 사용자가 실제 입력한 질문 원문
# 앞서 reservoir.py를 이용해서 생성한 inputs.csv와 states.npz를 활용해 각 모델의 Linear Memory Capacity를 평가하고 싶어.
#
# 현재 시점의 State Matrix를 이용해서 k step 이전의 입력 신호 u(n-k)를 복원하는 방식으로 진행하려고 해.
#
# sklearn의 Ridge를 이용해서 각 delay에 대한 readout을 학습하고, delay는 1부터 100까지 설정해줘. 현재 입력에 해당하는 delay 0은 별도로 계산하고 전체 Memory Capacity 합산에서는 제외해줘.
#
# 기존에 분리한 training, validation, test 데이터를 그대로 사용하고, inputs.csv에 포함된 washout 구간을 활용해서 과거 입력과 현재 상태의 시간 인덱스가 정확히 일치하도록 구성해줘.
#
# Ridge의 regularization parameter는 numpy의 logspace를 이용해서 10⁻⁸부터 10²까지 후보를 생성하고, 각 모델과 시간 조건에서 validation 데이터의 전체 delay 평균 MSE가 가장 작은 값을 선택해줘. Test 데이터는 최종 평가에만 사용해줘.
#
# 각 delay에서 실제 과거 입력과 예측값 사이의 Pearson correlation coefficient를 구하고, 이를 제곱해서 MC_k를 계산해줘. 전체 Memory Capacity는 delay 1부터 100까지의 MC_k를 합산해서 계산하고 싶어.
#
# 선형 완화 모델은 alpha = exp(-dt/tau)를 이용해서 이론식 MC_k = (1-alpha²) × alpha^(2k)를 계산하고, 시뮬레이션 결과와 비교해줘. 유한한 delay 범위의 이론적 합과 무한 범위의 이론적 합을 구분해줘.
#
# 원본 입력, 선형 완화 모델, 정적 등가회로, 동적 등가회로의 네 가지 조건을 모두 비교하고, 무기억 모델에서 나타나는 유한 표본에 의한 우연한 상관관계도 확인할 수 있도록 해줘.
#
# 각 모델의 delay별 MC 그래프, dt/tau에 따른 전체 Memory Capacity 그래프, 선형 완화 모델의 이론값과 계산값 비교 그래프, 대표 delay에서 실제 입력과 예측 입력을 비교하는 그래프를 생성해줘.
#
# 계산 결과는 pandas DataFrame으로 정리해서 CSV로 저장하고 모든 그래프는 고해상도 PNG와 PDF로 저장해줘. 이후 다른 온도와 전류 범위에서도 재사용할 수 있도록 memory_capacity.py에 함수 형태로 구현해줘.

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
PARTS = ("train", "validation", "test")
COLORS = dict(A="#52545d", B="#12758b", C="#8c55ae", D="#cd5127")


def make_targets(df, max_delay=100):
    """GPT 반영: 분할 전에 전체 입력의 절대 행 번호를 사용한다. 순환 이동 금지."""
    if not isinstance(max_delay, (int, np.integer)) or max_delay < 1:
        raise ValueError("max_delay는 양의 정수여야 합니다.")
    if not np.array_equal(df.step, np.arange(1, len(df)+1)):
        raise ValueError("step은 1부터 연속이어야 합니다.")
    if list(df.split.loc[df.split.ne(df.split.shift())]) != ["washout", *PARTS]:
        raise ValueError("washout, train, validation, test 순서를 확인하세요.")
    u = df.u.to_numpy(float)
    if not np.isfinite(u).all() or (df.split == "washout").sum() < max_delay:
        raise ValueError("입력값 또는 washout 길이를 확인하세요.")
    idx = {p: np.flatnonzero(df.split.to_numpy() == p) for p in PARTS}
    y = {p: u[rows[:, None] - np.arange(max_delay+1)] for p, rows in idx.items()}
    return idx, y


def theory(q, kmax):
    """B의 정상상태, 독립 입력. k=0은 두 합계에서 제외한다."""
    k = np.arange(kmax+1)
    curve = -np.expm1(-2*q) * np.exp(-2*q*k)
    infinite = np.exp(-2*q)
    finite = infinite * (-np.expm1(-2*q*kmax))
    np.testing.assert_allclose(curve[1:].sum(), finite, rtol=1e-12, atol=1e-15)
    return curve, finite, infinite


def select_ridge(x_train, y_train, x_val, y_val, grid):
    """공통 λ로 각 열을 독립적으로 회귀한다. 지연 1..K의 평균 MSE만 선택에 사용."""
    scores = []
    for lam in grid:
        reg = Ridge(alpha=float(lam), solver="svd", fit_intercept=True)
        reg.fit(x_train, y_train[:, 1:])
        scores.append(np.mean((reg.predict(x_val) - y_val[:, 1:])**2))
    if not np.isfinite(scores).all():
        raise ValueError("validation MSE가 유한하지 않습니다.")
    best = int(np.argmin(scores))
    # k=0은 선택된 λ를 공유하지만 선택 점수에는 관여하지 않는다.
    reg = Ridge(alpha=float(grid[best]), solver="svd", fit_intercept=True)
    reg.fit(x_train, y_train)
    return reg, np.asarray(scores), best


def pearson_columns(y, pred):
    """상수 열은 상관 미정의로 표시한다. 음의 상관도 원래 부호를 저장한다."""
    a, b = y-y.mean(0), pred-pred.mean(0)
    den = np.linalg.norm(a, axis=0)*np.linalg.norm(b, axis=0)
    valid = (np.ptp(y, axis=0)>0) & (np.ptp(pred, axis=0)>0) & (den>0)
    r = np.divide((a*b).sum(0), den, out=np.full_like(den, np.nan), where=valid)
    return np.clip(r, -1, 1)


def evaluate(folder, max_delay=100, examples=(1, 5, 10), grid=None):
    """기존 z 행렬과 입력을 읽는다. 검증 자료로 재학습하지 않는다."""
    folder = Path(folder)
    df = pd.read_csv(folder/"inputs.csv", encoding="utf-8-sig", float_precision="round_trip")
    idx, y = make_targets(df, max_delay)
    grid = np.logspace(-8, 2, 21) if grid is None else np.asarray(grid, float)
    if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid>0)):
        raise ValueError("Ridge 후보는 유한한 양수 배열이어야 합니다.")
    ks = np.arange(max_delay+1)
    reps = sorted({int(k) for k in examples if 1 <= k <= max_delay} or {1})
    summary, curves, tuning, predictions = [], [], [], []
    with np.load(folder/"states.npz", allow_pickle=False) as data, threadpool_limits(limits=1):
        names = {s.removesuffix("_z_train") for s in data.files if s.endswith("_z_train")}
        ratios = sorted(float(s[3:]) for s in names if s.startswith("B_q"))
        expected = {"A", "C"} | {f"{c}_q{q}" for q in ratios for c in "BD"}
        if not ratios or names != expected or not all(np.isfinite(q) and q>0 for q in ratios):
            raise ValueError("A, C 및 같은 q의 B, D가 필요합니다.")
        # A의 원본을 대조하여 다른 seed 또는 구간의 CSV 혼입을 검사한다.
        for p in PARTS:
            np.testing.assert_allclose(data[f"A_raw_{p}"], y[p][:, :1], atol=1e-14, rtol=0)
        for name in sorted(names):
            case = name[0]
            q = float(name[3:]) if case in "BD" else np.nan
            def state(part):
                x = data[f"{name}_z_{part}"]
                if x.shape != (len(idx[part]), 1 if case in "AB" else 6) or not np.isfinite(x).all():
                    raise ValueError(f"{name} {part} 행렬 크기 또는 유한성 오류")
                return x
            reg, scores, best = select_ridge(state("train"), y["train"],
                                             state("validation"), y["validation"], grid)
            # GPT 반영: 규제 계수가 확정된 후에만 시험 성능을 평가한다.
            target = y["test"]
            pred = reg.predict(state("test"))
            r = pearson_columns(target, pred)
            mc = r**2
            mse = ((target-pred)**2).mean(0)
            th, finite, infinite = (theory(q, max_delay) if case=="B" else
                                    (np.full(len(ks), np.nan), np.nan, np.nan))
            info = dict(model=name, case=case, dt_over_tau=q)
            tuning.append(pd.DataFrame(dict(**info, ridge_lambda=grid, val_mse=scores,
                                            selected=np.arange(len(grid))==best)))
            curves.append(pd.DataFrame(dict(**info, delay=ks, pearson_r=r, MC_k=mc,
                                            test_mse=mse, theory_MC_k=th)))
            # 미정의 r이 있으면 합계도 NaN으로 남긴다. 임의로 0을 대입하지 않는다.
            summary.append(dict(**info, ridge_lambda=grid[best], val_mse=scores[best],
                                MC_0=mc[0], max_delay=max_delay, MC_total=mc[1:].sum(),
                                undefined_delays=int(np.isnan(mc[1:]).sum()),
                                theory_finite=finite, theory_infinite=infinite,
                                test_mse=mse[1:].mean(), n_test=len(target)))
            for k in reps:
                predictions.append(pd.DataFrame(dict(**info, delay=k, step=idx["test"]+1,
                    target_step=idx["test"]+1-k, actual=target[:, k], predicted=pred[:, k])))
    return {"mc_summary": pd.DataFrame(summary), "mc_by_delay": pd.concat(curves, ignore_index=True),
            "ridge_validation": pd.concat(tuning, ignore_index=True),
            "mc_predictions": pd.concat(predictions, ignore_index=True)}


def save_plot(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out/f"{name}.{ext}", dpi=320, bbox_inches="tight")
    plt.close(fig)


def make_plots(tables, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s, d, p = (tables[k] for k in ("mc_summary","mc_by_delay","mc_predictions"))
    qs = sorted(s.loc[s.case=="B", "dt_over_tau"])
    kmax = int(s.max_delay.iloc[0])
    past = d[d.delay>0]
    def panel(title):
        nr = (len(qs)+1)//2
        fig, axes = plt.subplots(nr, 2, figsize=(12, 3*nr+.6), squeeze=False, layout="constrained")
        fig.suptitle(title, fontsize=15)
        for ax in axes.flat[len(qs):]:
            ax.axis("off")
        return fig, axes.ravel()
    for compare in (False, True):
        fig, axes = panel("B   |   Test vs. theory" if compare else "Linear memory   |   Test")
        for ax, q in zip(axes, qs):
            for c in ("B" if compare else "ACBD"):
                sub = past[past.model == (c if c in "AC" else f"{c}_q{q}")]
                ax.plot(sub.delay, sub.MC_k, color=COLORS[c], label=c, lw=1.35)
                if compare:
                    ax.plot(sub.delay, sub.theory_MC_k, "k--", label="Theory")
            ax.set(title=f"Δt/τ = {q:g}", xlabel="Delay k", ylabel="MC(k)", ylim=(0,None))
            ax.grid(alpha=.2)
            ax.legend(ncol=4, fontsize=8)
        save_plot(fig, out, "linear_theory" if compare else "memory_curves")

    fig, axes = plt.subplots(1, 2, figsize=(12,4.5), layout="constrained")
    for c in "ACBD":
        m = s[s.case==c].sort_values("dt_over_tau")
        if c in "AC":
            axes[0].axhline(m.MC_total.iloc[0], color=COLORS[c], ls="--", label=c)
            a = past[past.case==c]
            axes[1].plot(a.delay,a.MC_k,color=COLORS[c],label=c)
        else:
            axes[0].plot(qs,m.MC_total,"o-",color=COLORS[c],label=c)
            if c=="B":
                axes[0].plot(qs,m.theory_finite,"k--",label="B theory (finite)")
    axes[0].set(xscale="log", xlabel="Δt/τ", ylabel=f"Sum of MC(k), k = 1…{kmax}",title="Total memory")
    axes[1].set(xlabel="Delay k",ylabel="MC(k)",title="Memoryless controls · finite sample")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    save_plot(fig, out, "total_and_controls")

    # 각 q에 대해 대표 지연의 시험 첫 100개를 동일한 축에서 비교한다.
    for q in qs:
        reps = sorted(p.delay.unique())
        fig, axes = plt.subplots(len(reps),1, figsize=(12,2.65*len(reps)+.6),
                                 squeeze=False, layout="constrained")
        fig.suptitle(f"Test reconstruction   |   Δt/τ = {q:g}")
        for ax,k in zip(axes[:,0],reps):
            for c in "ACBD":
                m = c if c in "AC" else f"{c}_q{q}"
                a = p[(p.model==m)&(p.delay==k)].head(100)
                if c=="A":
                    ax.plot(a.step,a.actual,color="0.74",lw=2,label="Target")
                ax.plot(a.step,a.predicted,color=COLORS[c],lw=1.2,label=c)
            ax.set(ylabel=f"u(n−{k})",xlabel="Test step n")
            ax.grid(alpha=.2)
        axes[0,0].legend(ncol=5,fontsize=8)
        save_plot(fig,out,f"predictions_q{q}")


def main(folder=BASE/"reservoir", output=None, max_delay=100, examples=(1,5,10)):
    folder = Path(folder)
    out = Path(output) if output is not None else folder.parent/"memory_capacity"
    out.mkdir(parents=True, exist_ok=True)
    tables = evaluate(folder, max_delay, examples)
    for key, frame in tables.items():
        frame.to_csv(out/f"{key}.csv", index=False, encoding="utf-8-sig")
    cfg = folder/"config.json"
    metadata = dict(source=str(folder.resolve()), max_delay=max_delay,
                    reservoir=json.loads(cfg.read_text(encoding="utf-8-sig")) if cfg.exists() else None)
    (out/"mc_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    make_plots(tables, out/"figures")
    print(tables["mc_summary"][["model","ridge_lambda","MC_0","MC_total",
                                "theory_finite","theory_infinite","undefined_delays"]].to_string(index=False))
    print("저장 위치",out)
    return tables


if __name__ == "__main__":
    main()
