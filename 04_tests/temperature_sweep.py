"""STEP 4-4B. Run beside validate_reproducibility.py. Old results are read-only."""
# GPT 활용 기록 | GPT 초안 검토 후 사용자가 실제로 입력한 질문 원문
# 앞서 validate_reproducibility.py를 이용해서 2.5 K, 0.01~1.50 mA 조건에서 10개의 random seed에 대한 반복 실험을 완료했어.
#
# 이번에는 기존 프로그램의 함수를 재사용해서 전체 온도 및 전류 범위에서 Reservoir Computing 성능을 비교하고 싶어.
#
# numpy의 arange를 이용해서 2 K부터 6 K까지 0.5 K 간격의 온도 배열을 생성하고, 전류 범위는 0.01~1.50 mA와 0.01~3.00 mA의 두 가지 조건을 사용해줘.
#
# random seed는 기존과 동일하게 0부터 9까지 사용하고, dt/tau는 기존과 동일하게 0.1, 0.5, 1, 2, 5, 10으로 설정해줘.
#
# 기존 validate_reproducibility.py의 반복 실험 함수를 활용하고, 이미 계산이 완료된 2.5 K 저전류 조건은 기존 결과를 재사용해줘. 다른 조건도 완료된 결과가 존재하면 불러와서 중복 계산을 방지해줘.
#
# 모든 온도 및 전류 범위에서 같은 seed에 대해 동일한 정규화 입력 신호를 사용하고, 기존 training, validation, test 및 washout 조건을 유지해줘.
#
# 각 조건에 대해 Linear Memory Capacity, Delayed Product Task의 평균 R², 제곱 상관계수 합, Delay 1, 5, 10의 R² 및 NRMSE를 수집하고, 평균과 표준편차, 95% 신뢰구간을 하나의 pandas DataFrame으로 통합해줘.
#
# 동적 등가회로와 선형 완화 모델, 정적 등가회로 사이의 paired difference도 함께 정리하고 싶어.
#
# matplotlib을 이용해서 온도와 dt/tau에 따른 Linear Memory Capacity 및 비선형 계산 성능을 heatmap으로 나타내고, 두 전류 범위를 비교할 수 있도록 구성해줘.
#
# 추가로 기존 반복 실험에서 확인한 dt/tau=0.5의 Delay 1, dt/tau=0.1의 Delay 5와 10을 고정한 상태에서 온도별 성능 변화를 95% 신뢰구간이 포함된 error bar 그래프로 시각화해줘.
#
# 전체 조건에서 가장 높은 성능을 나타내는 온도와 시간 조건도 별도의 CSV로 정리하되, 사전에 정한 조건과 탐색을 통해 선택한 조건을 구분해줘.
#
# 계산 시간이 길어질 수 있으므로 진행률, 경과 시간, 예상 남은 시간을 터미널에 표시하고 프로그램이 중단되더라도 완료된 조건부터 이어서 실행할 수 있도록 구성해줘.
#
# 기존 결과를 덮어쓰지 않고 별도의 폴더에 통합 결과를 저장해줘. 모든 분석 결과는 CSV로 저장하고 그래프는 고해상도 PNG와 PDF로 저장해줘.
#
# 파일명은 temperature_sweep.py로 하고 함수 형태로 구현해줘.

from pathlib import Path
from datetime import datetime
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import validate_reproducibility as vr

TEMPS = tuple(np.arange(2., 6.01, .5))
RANGES = ((.01,1.50), (.01,3.00))
SEEDS = tuple(range(10))
FIXED = {1:.5, 5:.1, 10:.1}
BASE = vr.ROOT / "06_analysis" / "temperature_sweep"


def condition(temp, low, high, seeds):
    # 기존 run과 동일한 설정·저항표·소스 지문으로 폴더를 찾는다.
    cfg = dict(temperature_K=float(temp), i_min=float(low), i_max=float(high),
               ratios=vr.Q, washout=500, train=5000, validation=1000, test=2000)
    tag = vr.fingerprint(dict(**cfg, seeds=seeds, max_delay=100, examples=vr.K))
    return cfg, f"T{temp:g}_I{low:g}-{high:g}_{tag}"


def read_seed(paths, seed):
    for folder in paths:
        single = folder/f"seed_{seed:02d}"/"complete.csv"
        full = folder/"seed_metrics.csv"
        if single.exists() or full.exists():
            file = single if single.exists() else full
            frame = pd.read_csv(file, float_precision="round_trip")
            if file == full:
                frame = frame[frame.seed==seed].copy()
                if frame.empty:
                    continue
            vr.check(frame, seed)
            return frame, str(file)
    return None, None


def clock(seconds):
    m, s = divmod(round(seconds), 60)
    return f"{m//60:02}:{m%60:02}:{s:02}"


def collect(temps, ranges, seeds, old, cache):
    """GPT 반영: 기존 결과를 먼저 읽고 미완료 seed만 기존 run_seed로 계산한다."""
    start = time.monotonic()
    data, jobs, log = [], [], []
    def append(frame, cfg, file, status):
        keys = dict(T_K=cfg["temperature_K"], I_min_mA=cfg["i_min"], I_max_mA=cfg["i_max"])
        data.append(frame.assign(**keys))
        log.append(dict(**keys,seed=int(frame.seed.iloc[0]),status=status,file=str(file)))

    for lo,hi in ranges:
        for temp in temps:
            cfg, name = condition(temp,lo,hi,seeds)
            before = len(data)
            for seed in seeds:
                frame,file = read_seed((old/name,cache/name),seed)
                if frame is None:
                    jobs.append((cfg,name,seed))
                else:
                    append(frame,cfg,file,"reused")
            print(f"{temp:g} K | {lo:g}~{hi:g} mA | 재사용 {len(data)-before}/{len(seeds)}",flush=True)
            if len(data)==before and any(old.glob(name.rsplit("_",1)[0]+"_*")):
                print("기존 폴더와 지문 불일치. 다른 설정 또는 버전의 자료는 섞지 않습니다.",flush=True)
    total = len(data)+len(jobs)
    print(f"총 {total}개 중 {len(data)}개 재사용, {len(jobs)}개 계산",flush=True)
    begin = time.monotonic()
    for j,(cfg,name,seed) in enumerate(jobs,1):
        folder = cache/name/f"seed_{seed:02d}"
        folder.mkdir(parents=True,exist_ok=True)
        print(f"계산 중 {name} | seed {seed}",flush=True)
        with threadpool_limits(limits=1):
            frame = vr.run_seed(seed,cfg,folder)
        vr.check(frame,seed)
        file = folder/"complete.csv"
        vr.write_csv(frame,file)  # 임시 파일 저장 후 교체. 중단된 seed만 다시 실행.
        append(frame,cfg,file,"computed")
        now = time.monotonic()
        eta = (now-begin)*(len(jobs)-j)/j
        print(f"[{len(data)}/{total} | {len(data)/total:.1%}] 경과 {clock(now-start)} "
              f"| 남은 계산 {clock(eta)} (통합·그래프 제외)",flush=True)
    raw = pd.concat(data,ignore_index=True).sort_values(["I_max_mA","T_K","seed","model"])
    # 원본·선형 모델은 같은 u와 q에만 의존하므로 모든 조건에서 일치해야 한다.
    for key,g in raw[raw.case.isin(["A","B"])].groupby(["seed","model"]):
        vals = g[vr.METRICS].to_numpy()
        np.testing.assert_allclose(vals,np.broadcast_to(vals[0],vals.shape),
                                   rtol=1e-8,atol=1e-11,err_msg=f"공통 입력 대조군 확인: {key}")
    return raw,pd.DataFrame(log)


def integrate(raw):
    # seed별 D−대조군을 구한 후 표본 SD 및 양측 95% t 구간을 계산한다.
    keys = ["T_K","I_min_mA","I_max_mA"]
    stats, diffs, paired = [], [], []
    for cond, group in raw.groupby(keys):
        labels = dict(zip(keys,cond))
        delta = vr.paired_differences(group)
        stats.append(vr.summarize(group,"case").assign(**labels))
        diffs.append(delta.assign(**labels))
        paired.append(vr.summarize(delta,"comparison").assign(**labels))
    stats,diffs,paired = [pd.concat(x,ignore_index=True) for x in (stats,diffs,paired)]
    merged = pd.concat([stats.rename(columns={"case":"series"}).assign(kind="model"),
                        paired.rename(columns={"comparison":"series"}).assign(kind="paired")],
                       ignore_index=True)
    return merged,diffs


def select_conditions(stats):
    """고정 q는 모든 온도를 보존한다. 시험 평균 극값은 탐색용으로만 분류한다."""
    d = stats[stats.series=="D"].copy()
    fixed = pd.concat([d[(d.dt_over_tau==q)&d.metric.isin([f"R2_{k}",f"NRMSE_{k}"])]
                       .assign(delay=k,selection="fixed_q_delay") for k,q in FIXED.items()],
                      ignore_index=True)
    d["direction"] = np.where(d.metric.str.startswith("NRMSE"),"min","max")
    d["score"] = np.where(d.direction=="min",-d["mean"],d["mean"])
    best = []
    for cols,scope in [(["metric"],"all_ranges"),(["metric","I_min_mA","I_max_mA"],"within_range")]:
        winner = d.score.eq(d.groupby(cols).score.transform("max"))
        best.append(d[winner].drop(columns="score").assign(scope=scope,selection="exploratory_test_mean"))
    return fixed,pd.concat(best,ignore_index=True)


def plot_maps(stats, ranges, out):
    # 두 전류 범위의 동일 지표에 공통 색상 범위를 사용한다.
    for name,metrics in {"memory":["MC_total","mean_R2","sum_pearson_r2"],
                         "R2":["R2_1","R2_5","R2_10"],
                         "NRMSE":["NRMSE_1","NRMSE_5","NRMSE_10"]}.items():
        fig,axes = plt.subplots(3,len(ranges),figsize=(6*len(ranges),12),
                                squeeze=False,layout="constrained")
        fig.suptitle("Dynamic circuit · seed means   |   "+name)
        for row,metric in enumerate(metrics):
            a = stats[(stats.series=="D")&(stats.metric==metric)]
            lo,hi = a["mean"].min(),a["mean"].max()
            cmap = "viridis_r" if name=="NRMSE" else "viridis"
            if lo<0<hi:
                hi=max(abs(lo),hi)
                lo,cmap=-hi,"RdBu_r"
            for col,(lower,upper) in enumerate(ranges):
                ax=axes[row,col]
                mat=a[(a.I_min_mA==lower)&(a.I_max_mA==upper)].pivot(
                    index="T_K",columns="dt_over_tau",values="mean")
                im=ax.imshow(mat,aspect="auto",interpolation="nearest",cmap=cmap,vmin=lo,vmax=hi)
                ax.set_xticks(range(len(mat.columns)),[f"{q:g}" for q in mat.columns])
                ax.set_yticks(range(len(mat)),[f"{t:g}" for t in mat.index])
                ax.set(title=f"{metric}   |   {lower:.2f}–{upper:.2f} mA",
                       xlabel="Δt/τ",ylabel="Temperature (K)")
            fig.colorbar(im,ax=axes[row,:].tolist(),shrink=.85)
        vr.mc.save_plot(fig,out,"heatmap_"+name)


def plot_fixed(stats,ranges,out):
    for prefix in ("R2","NRMSE"):
        fig,axes=plt.subplots(3,3,figsize=(15,10),layout="constrained")
        fig.suptitle(f"Fixed conditions · {prefix}   |   Mean and pointwise 95% t CI")
        for row,(k,q) in enumerate(FIXED.items()):
            for ax,series in zip(axes[row],["D","D-B","D-C"]):
                a=stats[(stats.series==series)&(stats.metric==f"{prefix}_{k}")&(stats.dt_over_tau==q)]
                ax.axhline(1 if prefix=="NRMSE" and series=="D" else 0,color=".5",ls="--",lw=.8)
                for lower,upper in ranges:
                    b=a[(a.I_min_mA==lower)&(a.I_max_mA==upper)].sort_values("T_K")
                    ax.errorbar(b.T_K,b["mean"],yerr=b.ci_high-b["mean"],marker="o",
                                capsize=3,label=f"{lower:.2f}–{upper:.2f} mA")
                ax.set(title=f"{series}   |   k={k}, Δt/τ={q:g}",xlabel="Temperature (K)",
                       ylabel=prefix if series=="D" else "Δ"+prefix)
                ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        vr.mc.save_plot(fig,out,"fixed_"+prefix)


def run_sweep(temps=TEMPS,ranges=RANGES,seeds=SEEDS,old=vr.OUT,output=BASE):
    start=time.monotonic()
    temps,ranges,seeds=tuple(temps),tuple(ranges),tuple(seeds)
    if len(seeds)<2 or any(not a or len(set(a))!=len(a) for a in (temps,ranges,seeds)):
        raise ValueError("조건 중복 또는 seed 수를 확인하세요.")
    if any(t not in TEMPS for t in temps) or any(not .01<=lo<hi<=3 for lo,hi in ranges):
        raise ValueError("측정 범위 밖입니다.")
    root=Path(output)
    raw,log=collect(temps,ranges,seeds,Path(old),root/"cache")
    stats,diff=integrate(raw)
    fixed,best=select_conditions(stats)
    out=root/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    for name,frame in dict(all_statistics=stats,seed_metrics=raw,paired_differences=diff,
                           fixed_conditions=fixed,exploratory_best=best,run_manifest=log).items():
        vr.write_csv(frame,out/(name+".csv"))
    print("통합 CSV 저장 완료. 그래프 생성 중",flush=True)
    figures=out/"figures"
    figures.mkdir()
    plot_maps(stats,ranges,figures)
    plot_fixed(stats,ranges,figures)
    print(f"100% 완료 | 경과 {clock(time.monotonic()-start)} | {out}",flush=True)
    return stats,out


if __name__=="__main__":
    run_sweep()
