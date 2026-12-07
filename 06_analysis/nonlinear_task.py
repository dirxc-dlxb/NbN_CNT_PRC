"""STEP 4-3. Delayed product task. Place beside memory_capacity.py."""
# GPT 활용 기록 | GPT가 제안한 초안을 바탕으로 사용자가 실제 입력한 질문 원문
# 앞서 memory_capacity.py를 이용해서 각 모델의 Linear Memory Capacity를 평가했어.
#
# 이번에는 비선형성과 기억 능력이 동시에 필요한 계산 과제를 수행하기 위해 현재 입력과 과거 입력의 곱을 예측하는 Delayed Product Task를 구현하고 싶어.
#
# 기존 reservoir.py에서 생성한 inputs.csv와 states.npz를 이용하고, 목표값은 y(n) = u(n) × u(n-k)로 설정해줘. delay는 1부터 100까지 사용하고 싶어.
#
# 기존 memory_capacity.py에서 구현한 시간 인덱스 정렬과 데이터 분할 방식을 재사용하고, 동일한 training, validation, test 조건을 유지해줘.
#
# sklearn의 Ridge를 이용해서 각 delay에 대한 readout을 학습하고, regularization parameter는 numpy의 logspace를 이용해 10⁻¹²부터 10⁴까지 탐색해줘. Validation 데이터의 평균 MSE를 기준으로 최적값을 선택하고 test 데이터는 최종 평가에만 사용해줘.
#
# 원본 입력, 선형 완화 모델, 정적 등가회로, 동적 등가회로의 네 가지 조건을 모두 비교하고, 각 delay에 대해 MSE, RMSE, NRMSE, 결정계수 R², Pearson correlation coefficient의 제곱을 계산해줘.
#
# NRMSE는 target의 표준편차로 정규화하고, 결정계수 R²가 음수일 경우에도 그대로 기록해줘. Pearson correlation coefficient의 제곱과 결정계수 R²를 구분해서 저장해줘.
#
# 각 모델의 delay별 계산 성능, dt/tau에 따른 성능 변화, 대표 delay에서 실제 target과 예측값 비교, 모델별 성능 heatmap을 matplotlib으로 시각화해줘.
#
# 기존 Linear Memory Capacity 결과와 비교할 수 있도록 대표 delay는 1, 5, 10으로 설정하고, 각 모델의 delay별 제곱 상관계수 합도 별도로 저장해줘.
#
# 계산 결과는 pandas DataFrame으로 정리해서 CSV로 저장하고 모든 그래프는 고해상도 PNG와 PDF로 저장해줘. 이후 다른 온도와 전류 범위에서도 재사용할 수 있도록 nonlinear_task.py에 함수 형태로 구현해줘.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from memory_capacity import make_targets, pearson_columns, save_plot

BASE = Path(__file__).resolve().parent
COLORS = dict(A="#505562", B="#007a86", C="#884aab", D="#d24e20")


def product_targets(df, max_delay=100):
    # GPT 반영: 기존 절대 인덱스와 washout을 유지한다. 열 0은 k=1이다.
    idx, lagged = make_targets(df, max_delay)
    targets = {p: a[:, :1] * a[:, 1:] for p, a in lagged.items()}
    return idx, targets


def fit_readout(x, y, xv, yv, grid):
    """다중 출력 Ridge는 동일 λ에서 지연별 계수를 각각 학습한다."""
    scores = []
    best_model, minimum = None, np.inf
    for lam in grid:
        model = Ridge(alpha=float(lam), fit_intercept=True, solver="svd")
        model.fit(x, y)
        error = model.predict(xv).reshape(yv.shape) - yv
        score = np.mean(error**2)
        if not np.isfinite(score):
            raise ValueError("검증 MSE가 유한하지 않습니다.")
        scores.append(score)
        if score < minimum:
            minimum, best_model = score, model
    return best_model, np.array(scores)


def metrics(y, pred):
    # GPT 반영: 시험 표적의 모집단 표준편차로 정규화한다. 음수 R²를 유지한다.
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("예측 배열을 확인하세요.")
    mse = np.mean((y-pred)**2, axis=0)
    std = y.std(axis=0, ddof=0)
    valid = (np.ptp(y, axis=0)>0) & (std>0)
    scale = np.where(valid, std, np.nan)
    r = pearson_columns(y, pred)
    return pd.DataFrame(dict(delay=np.arange(1, y.shape[1]+1), target_std=std,
                             MSE=mse, RMSE=np.sqrt(mse), NRMSE=np.sqrt(mse)/scale,
                             R2=1-mse/scale**2, pearson_r=r, pearson_r2=r**2))


def evaluate(folder, max_delay=100, examples=(1,5,10), grid=None):
    folder = Path(folder)
    df = pd.read_csv(folder/"inputs.csv", encoding="utf-8-sig", float_precision="round_trip")
    idx, y = product_targets(df, max_delay)
    grid = np.logspace(-12, 4, 33) if grid is None else np.asarray(grid, float)
    if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid>0)):
        raise ValueError("규제 계수는 유한한 양수여야 합니다.")
    reps = sorted({int(k) for k in examples if 1 <= k <= max_delay} or {1})
    results, tuning, predictions, summary = [], [], [], []
    with np.load(folder/"states.npz", allow_pickle=False) as data, threadpool_limits(limits=1):
        names = {k.removesuffix("_z_train") for k in data.files if k.endswith("_z_train")}
        qs = sorted(float(k[3:]) for k in names if k.startswith("B_q"))
        if not qs or names != {"A","C"} | {f"{c}_q{q}" for c in "BD" for q in qs}:
            raise ValueError("A, C와 동일한 q의 B, D가 필요합니다.")
        for name in ["A","C"] + [f"{c}_q{q}" for q in qs for c in "BD"]:
            case = name[0]
            q = float(name[3:]) if case in "BD" else np.nan
            info = dict(model=name, case=case, dt_over_tau=q)
            def state(p):
                # CSV와 NPZ가 같은 입력열과 분할을 사용했는지 확인한다.
                np.testing.assert_allclose(data[f"A_raw_{p}"][:,0], df.u.to_numpy()[idx[p]],
                                           atol=1e-14, rtol=0)
                x = data[f"{name}_z_{p}"]
                if x.shape != (len(idx[p]), 1 if case in "AB" else 6) or not np.isfinite(x).all():
                    raise ValueError(f"{name} {p} 상태 행렬 오류")
                return x

            # GPT 반영: test는 λ 선택 함수에 전달하지 않는다.
            model, scores = fit_readout(state("train"), y["train"],
                                        state("validation"), y["validation"], grid)
            best = int(scores.argmin())
            tuning.append(pd.DataFrame(dict(**info, ridge_lambda=grid, val_mse=scores,
                                            selected=np.arange(len(grid))==best)))
            actual = y["test"]
            pred = model.predict(state("test")).reshape(actual.shape)
            m = metrics(actual, pred)
            results.append(m.assign(**info, ridge_lambda=model.alpha))
            summary.append(dict(**info, ridge_lambda=model.alpha, val_mse=scores[best],
                                grid_edge=best in (0,len(grid)-1), max_delay=max_delay,
                                **{"mean_"+key:m[key].mean(skipna=False)
                                   for key in ("MSE","RMSE","NRMSE","R2","pearson_r2")},
                                sum_pearson_r2=m.pearson_r2.sum(skipna=False),
                                undefined_r=int(m.pearson_r2.isna().sum()),
                                undefined_R2=int(m.R2.isna().sum())))
            for k in reps:
                predictions.append(pd.DataFrame(dict(**info, delay=k, step=idx["test"]+1,
                    past_step=idx["test"]+1-k, actual=actual[:,k-1], predicted=pred[:,k-1])))
    return dict(product_summary=pd.DataFrame(summary),
                product_by_delay=pd.concat(results,ignore_index=True),
                product_validation=pd.concat(tuning,ignore_index=True),
                product_predictions=pd.concat(predictions,ignore_index=True))


def plot_results(tables, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, s, p = [tables["product_"+k] for k in ("by_delay","summary","predictions")]
    qs = sorted(s.loc[s.case=="B","dt_over_tau"])
    def name(c,q):
        return c if c in "AC" else f"{c}_q{q}"

    for field, title in [("R2","Test R²"), ("pearson_r2","Squared Pearson correlation")]:
        fig, axes = plt.subplots((len(qs)+1)//2,2,squeeze=False,figsize=(12,3*((len(qs)+1)//2)),
                                 layout="constrained")
        fig.suptitle(f"Delayed product   |   {title}")
        for ax,q in zip(axes.flat,qs):
            for c in "ACBD":
                a = d[d.model==name(c,q)]
                ax.plot(a.delay,a[field],color=COLORS[c],label=c,lw=1.3)
            ax.set(title=f"Δt/τ = {q:g}",xlabel="Delay k",ylabel=title)
            ax.grid(alpha=.2)
            ax.legend(ncol=4,fontsize=8)
        for ax in axes.ravel()[len(qs):]:
            ax.axis("off")
        save_plot(fig,out,"delay_"+field)

    fig, axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for ax,key,label in zip(axes.flat,["mean_R2","mean_NRMSE","mean_MSE","sum_pearson_r2"],
                            ["Mean R²","Mean NRMSE","Mean MSE","Sum of Pearson r²"]):
        for c in "ACBD":
            a = s[s.case==c].sort_values("dt_over_tau")
            if c in "AC":
                ax.axhline(a[key].iloc[0],ls="--",color=COLORS[c],label=c)
            else:
                ax.plot(qs,a[key],"o-",color=COLORS[c],label=c)
        ax.set(xscale="log",xlabel="Δt/τ",ylabel=label)
        ax.legend(ncol=2,fontsize=8)
        ax.grid(alpha=.2)
    save_plot(fig,out,"product_vs_q")

    fig, axes = plt.subplots(2,1,figsize=(14,9),layout="constrained")
    for ax,key,title in zip(axes,["R2","pearson_r2"],["Test R²","Squared Pearson correlation"]):
        tab = d.pivot(index="model",columns="delay",values=key).loc[s.model.tolist()]
        limit = max(1e-12, np.nanmax(np.abs(tab.to_numpy()),initial=0.))
        im = ax.imshow(tab,aspect="auto",interpolation="nearest",
                       cmap="RdBu_r" if key=="R2" else "viridis",
                       vmin=-limit if key=="R2" else 0,vmax=limit)
        ticks = np.unique(np.linspace(0,len(tab.columns)-1,min(11,len(tab.columns))).round().astype(int))
        ax.set_xticks(ticks,tab.columns[ticks])
        ax.set_yticks(np.arange(len(tab)),tab.index)
        ax.set(title=title,xlabel="Delay k")
        fig.colorbar(im,ax=ax)
    save_plot(fig,out,"product_heatmap")

    delays = sorted(p.delay.unique())
    for q in qs:
        fig,axes = plt.subplots(len(delays),1,squeeze=False,figsize=(12,2.7*len(delays)+.6),
                                layout="constrained")
        fig.suptitle(f"Test product reconstruction   |   Δt/τ = {q:g}")
        for ax,k in zip(axes[:,0],delays):
            for c in "ACBD":
                a = p[(p.model==name(c,q)) & (p.delay==k)].head(100)
                if c=="A":
                    ax.plot(a.step,a.actual,color="0.68",lw=2,label="Target")
                ax.plot(a.step,a.predicted,color=COLORS[c],lw=1.2,label=c)
            ax.set(xlabel="Step n",ylabel=f"u(n) u(n−{k})")
            ax.grid(alpha=.2)
        axes[0,0].legend(ncol=5,fontsize=8)
        save_plot(fig,out,f"product_predictions_q{q}")


def main(folder=BASE/"reservoir", output=None, max_delay=100, examples=(1,5,10)):
    folder = Path(folder)
    out = Path(output) if output is not None else folder.parent/"nonlinear_task"
    out.mkdir(parents=True,exist_ok=True)
    tables = evaluate(folder,max_delay,examples)
    for key,frame in tables.items():
        frame.to_csv(out/f"{key}.csv",index=False,encoding="utf-8-sig")
    cfg = folder/"config.json"
    meta = dict(source=str(folder.resolve()),max_delay=max_delay,examples=list(examples),
                reservoir=json.loads(cfg.read_text(encoding="utf-8-sig")) if cfg.exists() else None)
    (out/"product_config.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    plot_results(tables,out/"figures")
    print(tables["product_summary"].to_string(index=False))
    print("저장 위치",out)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=BASE/"reservoir")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    main(args.folder,args.output)
