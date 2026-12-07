"""STEP 4-4A | Paired input-seed study. Run from NbN_CNT_PRC/04_tests."""
# GPT 활용 기록 | GPT 제안 후 사용자가 실제로 입력한 질문 원문
# 앞서 reservoir.py, memory_capacity.py, nonlinear_task.py를 이용해서 2.5 K에서 Linear Memory Capacity와 Delayed Product Task의 성능을 평가했어.
#
# 현재 결과는 random seed 42에서 얻은 결과이므로 입력 신호에 따른 결과의 재현성을 확인하고 싶어.
#
# 기존에 구현한 함수들을 재사용해서 온도는 2.5 K, 전류 범위는 0.01~1.50 mA로 유지하고, random seed는 0부터 9까지 총 10개를 사용해 반복 실험을 진행해줘.
#
# 각 seed에서는 원본 입력, 선형 완화 모델, 정적 등가회로, 동적 등가회로에 동일한 입력 신호를 적용하고 dt/tau는 기존과 동일하게 0.1, 0.5, 1, 2, 5, 10을 사용해줘.
#
# 기존 training, validation, test 데이터 길이와 washout 조건을 유지하고, 각 반복 실험에서 validation 데이터를 이용해 Ridge의 최적 regularization parameter를 선택해줘.
#
# Linear Memory Capacity의 전체 합과 대표 delay별 MC, Delayed Product Task의 전체 평균 R², 제곱 상관계수 합, delay 1, 5, 10에서의 R²와 NRMSE를 기록해줘.
#
# 각 모델과 시간 조건에서 10개 seed의 평균, 표본 표준편차, 95% 신뢰구간을 계산하고 동일한 seed에서 동적 등가회로와 다른 대조군 사이의 성능 차이도 함께 계산해줘.
#
# 반복 계산 시간을 줄이기 위해 각 seed의 개별 그래프는 생성하지 않고 최종 통계 결과만 error bar와 heatmap으로 시각화해줘.
#
# 반복 중 프로그램이 중단되더라도 완료한 seed의 결과를 불러와 이어서 실행할 수 있도록 구성하고, 진행 상황과 예상 남은 시간을 터미널에 표시해줘.
#
# 기존 seed 42의 결과 파일은 덮어쓰지 않고 별도의 폴더에 저장해줘. 모든 결과는 CSV로 저장하고 그래프는 PNG와 PDF로 저장해줘.
#
# 파일명은 validate_reproducibility.py로 하고 이후 온도와 전류 범위를 변경해서 재사용할 수 있도록 함수 형태로 구현해줘.

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"03_model"), str(ROOT/"06_analysis")]
import reservoir as res
import memory_capacity as mc
import nonlinear_task as product
import resistance
import circuit
import dynamic_circuit
import data_loader

Q = (0.1, 0.5, 1., 2., 5., 10.)
K = (1, 5, 10)
METRICS = ["MC_total", "MC_1", "MC_5", "MC_10", "mean_R2", "sum_pearson_r2",
           "R2_1", "R2_5", "R2_10", "NRMSE_1", "NRMSE_5", "NRMSE_10"]
OUT = ROOT/"06_analysis"/"reproducibility"


def write_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def fingerprint(config):
    """코드·입력표·조건이 바뀌면 다른 폴더를 사용한다."""
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for mod in (res, mc, product, resistance, circuit, dynamic_circuit, data_loader):
        h.update(Path(mod.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    for name, table in sorted(resistance._tables().items()):
        h.update(name.encode())
        h.update(str(list(table.columns)).encode())
        h.update(table.to_numpy(dtype=float).tobytes())
    return h.hexdigest()[:12]


def run_seed(seed, config, folder):
    """GPT 반영: 같은 상태를 두 과제에 공유한다. 기존 main의 그림 생성은 생략한다."""
    result = res.build_reservoir(seed=seed, **config)
    if not result["metrics"].passed.all():
        raise ValueError(f"seed {seed}: 상태 검증 실패")
    # 기존 evaluate 함수가 요구하는 입력과 상태만 임시 저장한다.
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        result["input"].to_csv(path/"inputs.csv", index=False)
        arrays = {f"{name}_z_{p}":entry["z"][p]
                  for name, entry in result["states"].items() for p in res.SPLITS}
        for p in res.SPLITS:
            arrays[f"A_raw_{p}"] = result["states"]["A"]["raw"][p]
        np.savez(path/"states.npz", **arrays)
        linear = mc.evaluate(path, max_delay=100, examples=K)
        nonlinear = product.evaluate(path, max_delay=100, examples=K)
    # 기존 두 분석의 λ 후보 범위를 각각 유지한다.
    for key, frame in {**linear, **nonlinear, "state_metrics":result["metrics"]}.items():
        write_csv(frame.assign(seed=seed), folder/f"{key}.csv")
    m = linear["mc_summary"].set_index("model")
    p = nonlinear["product_summary"].set_index("model")
    lm = linear["mc_by_delay"].set_index(["model","delay"])
    npd = nonlinear["product_by_delay"].set_index(["model","delay"])
    rows = []
    for name in m.index:
        a, b = m.loc[name], p.loc[name]
        row = dict(seed=seed, model=name, case=a.case, dt_over_tau=a.dt_over_tau,
                   MC_total=a.MC_total, MC_0=a.MC_0, mean_R2=b.mean_R2,
                   sum_pearson_r2=b.sum_pearson_r2, mc_lambda=a.ridge_lambda,
                   product_lambda=b.ridge_lambda, mc_val_mse=a.val_mse,
                   product_val_mse=b.val_mse, mc_edge=a.ridge_lambda in (1e-8,100.),
                   product_edge=b.grid_edge)
        for k in K:
            row[f"MC_{k}"] = lm.loc[(name,k),"MC_k"]
            for metric in ("R2","NRMSE"):
                row[f"{metric}_{k}"] = npd.loc[(name,k),metric]
        rows.append(row)
    return pd.DataFrame(rows)


def check(frame, seed):
    names = {"A","C"} | {f"{c}_q{q}" for c in "BD" for q in Q}
    if (len(frame)!=len(names) or set(frame.model)!=names or not frame.seed.eq(seed).all()
            or not np.isfinite(frame[METRICS].to_numpy()).all()):
        raise ValueError(f"seed {seed}: 누락·중복·미정의 지표 확인 필요")


def paired_differences(raw):
    """D−A, D−B(q 동일), D−C. A와 C는 q와 무관한 동일 참조값."""
    by_key = raw.set_index(["seed","model"])
    rows = []
    for d in raw[raw.case=="D"].itertuples():
        for c in "ABC":
            ref = f"B_q{d.dt_over_tau}" if c=="B" else c
            base = by_key.loc[(d.seed,ref)]
            row = dict(seed=d.seed, comparison="D-"+c, dt_over_tau=d.dt_over_tau)
            row.update({key:getattr(d,key)-base[key] for key in METRICS})
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(frame, group):
    """GPT 반영: seed가 표본 단위. 차이는 먼저 짝지은 뒤 t 구간 계산."""
    rows = []
    for (label,q), block in frame.groupby([group,"dt_over_tau"],dropna=False):
        n = len(block)
        if n < 2 or block.seed.nunique()!=n:
            raise ValueError("서로 다른 seed가 최소 2개 필요합니다.")
        for key in METRICS:
            x = block[key]
            mean, sd = x.mean(), x.std(ddof=1)
            half = t.ppf(.975,n-1)*sd/np.sqrt(n)
            rows.append({group:label,"dt_over_tau":q,"metric":key,"n":n,
                         "mean":mean,"sample_sd":sd,"ci_low":mean-half,"ci_high":mean+half})
    return pd.DataFrame(rows)


def plot_stats(stats, paired, out, title):
    out.mkdir(exist_ok=True)
    for table, group, filename in [(stats,"case","performance"),(paired,"comparison","paired")]:
        for page in range(2):
            fig, axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
            fig.suptitle(f"{title}   |   {filename}   |   mean and 95% t CI")
            for ax,key in zip(axes.flat,METRICS[6*page:6*page+6]):
                sub = table[table.metric==key]
                if group=="comparison":
                    ax.axhline(0,color="0.5",lw=.8)
                for j,(label,a) in enumerate(sub.groupby(group)):
                    color = ["#53606d","#007578","#9253ac","#cb4a1d"][j]
                    if a.dt_over_tau.isna().all():
                        r = a.iloc[0]
                        ax.axhline(r["mean"],ls="--",color=color,label=label)
                        ax.axhspan(r.ci_low,r.ci_high,color=color,alpha=.1)
                    else:
                        ax.errorbar(a.dt_over_tau,a["mean"],yerr=a.ci_high-a["mean"],
                                    marker="o",ms=4,capsize=3,color=color,label=label)
                ax.set(xscale="log",xlabel="Δt/τ",title=key)
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
            mc.save_plot(fig,out,f"{filename}_ci_{page+1}")
    # 각 패널별 독립적인 색 범위. 0을 중심으로 표시한다.
    for page in range(2):
        fig, axes = plt.subplots(2,3,figsize=(16,7),layout="constrained")
        fig.suptitle(title+"   |   Paired means (D minus control)   |   NRMSE: lower is better")
        for ax,key in zip(axes.flat,METRICS[6*page:6*page+6]):
            a = paired[paired.metric==key].pivot(index="comparison",columns="dt_over_tau",values="mean")
            limit = max(abs(a.to_numpy()).max(),1e-14)
            im = ax.imshow(a,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
            ax.set_xticks(range(len(a.columns)),[f"{q:g}" for q in a.columns])
            ax.set_yticks(range(len(a)),a.index)
            ax.set(title=key,xlabel="Δt/τ")
            for (i,j),v in np.ndenumerate(a.to_numpy()):
                ax.text(j,i,f"{v:.2g}",ha="center",va="center",fontsize=8,
                        color="white" if abs(v)>.55*limit else "black")
            fig.colorbar(im,ax=ax,shrink=.75)
        mc.save_plot(fig,out,f"paired_heatmap_{page+1}")


def run(temperature_K=2.5, i_min=0.01, i_max=1.50, seeds=range(10), output=OUT):
    seeds = tuple(seeds)
    if len(set(seeds))!=len(seeds) or len(seeds)<2:
        raise ValueError("중복 없는 seed 최소 2개가 필요합니다.")
    config = dict(temperature_K=float(temperature_K), i_min=float(i_min), i_max=float(i_max),
                  ratios=Q, washout=500, train=5000, validation=1000, test=2000)
    meta = dict(**config,seeds=seeds,max_delay=100,examples=K)
    tag = fingerprint(meta)
    out = Path(output)/f"T{temperature_K:g}_I{i_min:g}-{i_max:g}_{tag}"
    out.mkdir(parents=True,exist_ok=True)
    write_csv(pd.DataFrame([dict(parameter=k,value=str(v)) for k,v in meta.items()]),out/"settings.csv")
    print("저장 위치",out,flush=True)
    done = {}
    for seed in seeds:
        f = out/f"seed_{seed:02d}"/"complete.csv"
        if f.exists():
            frame = pd.read_csv(f,float_precision="round_trip")
            check(frame,seed)
            done[seed] = frame
    print(f"기존 결과 {len(done)}/{len(seeds)}개 재사용",flush=True)
    start, fresh = time.monotonic(), 0
    for seed in seeds:
        if seed in done:
            continue
        folder = out/f"seed_{seed:02d}"
        folder.mkdir(exist_ok=True)
        print(f"seed {seed} 계산 중",flush=True)
        with threadpool_limits(limits=1):
            frame = run_seed(seed,config,folder)
        check(frame,seed)
        # 결과 CSV가 모두 저장된 뒤 마지막으로 완료 파일을 원자적으로 교체한다.
        write_csv(frame,folder/"complete.csv")
        done[seed] = frame
        fresh += 1
        seconds = (time.monotonic()-start)/fresh*(len(seeds)-len(done))
        print(f"[{len(done)}/{len(seeds)}] seed {seed} 완료 | 남은 계산 약 {seconds:.0f}초 (그림 제외)",flush=True)
    raw = pd.concat([done[s] for s in seeds],ignore_index=True)
    diff = paired_differences(raw)
    stats, paired = summarize(raw,"case"), summarize(diff,"comparison")
    for name,frame in (("seed_metrics",raw),("paired_differences",diff),
                       ("model_statistics",stats),("paired_statistics",paired)):
        write_csv(frame,out/f"{name}.csv")
    print("최종 그래프 저장 중",flush=True)
    plot_stats(stats,paired,out/"figures",f"{temperature_K:g} K   |   {i_min:g}–{i_max:g} mA   |   n={len(seeds)}")
    print("완료",out)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature",type=float,default=2.5)
    parser.add_argument("--i-min",type=float,default=.01)
    parser.add_argument("--i-max",type=float,default=1.5)
    args=parser.parse_args()
    run(args.temperature,args.i_min,args.i_max)
