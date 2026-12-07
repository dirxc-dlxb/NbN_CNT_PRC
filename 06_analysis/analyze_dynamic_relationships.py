"""STEP 5-4A. Exploratory associations, no simulation or readout fitting.
Place in 06_analysis. Use --help for explicit run directory options.
"""
# GPT 활용 기록 | 실제 질문 발췌
# "각 성능 지표와 비교하는 동적 물리량은 반드시 동일한 dt/tau 조건에서 가져오고, 저전류 영역과 전체 전류 영역을 구분해줘."
# "온도 표본이 9개이므로 permutation test를 이용해 양측 p-value를 계산하고, Benjamini–Hochberg 및 Holm 방식으로 다중 비교 보정을 적용해줘."
# 반영: 조건별 일대일 병합, 입력 검증, 순열 전수 열거, 분석별 다중비교 보정 및 그림 생성.
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from itertools import permutations
from math import factorial
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
T, Q = "T_K", "dt_over_tau"
KEY = [T, "I_min_mA", "I_max_mA", Q]
FIX = {"R2_1": .5, "R2_5": .1, "R2_10": .1, "MC_total": .1}
PAIRS = ["V12","V13","V14","V32","V24","V34"]
DYN = ["NL_K7","NL_K100","PR_centered","PR_standardized","EVR1","EVR2","EVR3"] + [
    f"r2_{k}_{agg}" for k in (1,5,10) for agg in ("mean","max")]
STATIC = ["NL_mean","NL_max","NL_V32","NL_V24","PR_centered","PR_standardized"]
ALL = DYN + [f"{src}_{m}" for src in ("exp","model") for m in STATIC]
REG = {1.5:"low",3.0:"full"}
FILES = ["nl_statistics.csv","svd_statistics.csv","correlation_statistics.csv"]
LABEL = {"low":"0.01–1.50 mA","full":"0.01–3.00 mA"}


def locate(base, folder, names, explicit=None):
    root = Path(explicit) if explicit else base/folder
    if not explicit and all((base/n).is_file() for n in names):
        return base
    dirs = sorted(p.parent for p in root.rglob(names[0])
                  if all((p.parent/n).is_file() for n in names))
    if len(dirs)!=1:
        raise ValueError(f"{root}: {names} 파일 세트 {len(dirs)}개. --{folder.split('_')[0]} 로 해당 폴더를 지정하세요. {dirs}")
    return dirs[0]


def check(d, keys, cols, size, name):
    if len(d)!=size or d.duplicated(keys).any() or d[keys].isna().any().any():
        raise ValueError(f"{name}: 중복 또는 누락. expected={size}, found={len(d)}")
    if not np.isfinite(d[cols].to_numpy(float)).all():
        raise ValueError(f"{name}: NaN/Inf")
    if "n" in d and not d.n.eq(10).all():
        raise ValueError(f"{name}: n must equal 10")


def merge_data(dynamic, sweep, physical):
    nl,sv,c = [pd.read_csv(Path(dynamic)/n) for n in FILES]
    perf = pd.read_csv(Path(sweep)/"all_statistics.csv")
    static = pd.read_csv(Path(physical)/"merged_metrics.csv")
    grid = pd.MultiIndex.from_product([np.arange(2,6.1,.5),[.01],list(REG),
                                      [.1,.5,1.,2.,5.,10.]], names=KEY).to_frame(index=False)
    grid["region"] = grid.I_max_mA.map(REG)
    def join(d):
        nonlocal grid
        grid = grid.merge(d.reset_index(), how="left",on=KEY,validate="1:1")
    a = nl[nl.history_k.isin([7,100]) & nl.pair.isin(PAIRS)]
    check(a,KEY+["history_k","pair"],["NL_mean"],1296,"NL")
    # 6개 채널의 seed 평균을 같은 가중치로 평균한다.
    join(a.groupby(KEY+["history_k"]).NL_mean.mean().unstack().add_prefix("NL_K"))
    for mode in ("centered","standardized"):
        b = sv[(sv.split=="test") & (sv["mode"]==mode)]
        cols = ["PR_mean"] + ([f"EVR{i}_mean" for i in (1,2,3)] if mode=="standardized" else [])
        check(b,KEY,cols,108,mode)
        join(b.set_index(KEY)[cols].rename(columns=lambda x:x.split("_")[0] if x!="PR_mean" else "PR_"+mode))
    for k in (1,5,10):
        h = c[(c.delay==k) & c.pair.isin(PAIRS)]
        check(h,KEY+["pair"],["pearson_sq_mean"],648,f"delay {k}")
        # max of seed-averaged r² across channels; not the average of seed-wise maxima.
        join(h.groupby(KEY).pearson_sq_mean.agg(["mean","max"]).add_prefix(f"r2_{k}_"))
    p = perf[(perf.kind=="model") & (perf.series=="D") & perf.metric.isin(FIX)]
    check(p,KEY+["metric"],["mean"],432,"D")
    join(p.pivot(index=KEY,columns="metric",values="mean"))
    for src in ("exp","model"):
        z = static[static.source==src]
        keys = ["region",T]
        check(z,keys,STATIC+list(FIX),18,src)
        grid = grid.merge(z[keys+STATIC].rename(columns={m:src+"_"+m for m in STATIC}),
                          on=keys,how="left",validate="m:1")
        # 이전 정적 분석에서 복사된 성능은 실행 세트 일치 여부 확인에만 사용한다.
        for m,q in FIX.items():
            ref = grid[grid[Q]==q].merge(z[keys+[m]],on=keys,suffixes=("","_old"),validate="1:1")
            if len(ref)!=18 or not np.allclose(ref[m],ref[m+"_old"],rtol=1e-7,atol=1e-10):
                raise ValueError(f"{src} {m}: all_statistics와 merged_metrics의 고정 조건 불일치")
    check(grid,KEY,ALL+list(FIX),108,"merged")
    return grid.sort_values(KEY).reset_index(drop=True)


@lru_cache(None)
def indices(n):
    # 9! 또는 6! 순열을 작은 정수 인덱스로 한 번만 저장한다.
    return np.fromiter(permutations(range(n)),dtype=np.dtype((np.int16,n)),count=factorial(n))


def exact(x,y,method):
    """Permute y labels. Two-sided p = fraction with |r_perm| >= |r_obs|."""
    x,y = np.asarray(x,float),np.asarray(y,float)
    if x.ndim==1:
        x=x[:,None]
    if method=="Spearman":
        x,y = stats.rankdata(x,axis=0),stats.rankdata(y)
    valid = (np.ptp(x,axis=0)>0) & (np.ptp(y)>0)
    r = np.full(x.shape[1],np.nan)
    p = r.copy()
    if valid.any():
        a,b = x[:,valid]-x[:,valid].mean(0), y-y.mean()
        a /= np.linalg.norm(a,axis=0)
        b /= np.linalg.norm(b)
        obs = b@a
        idx = indices(len(b))
        count = np.zeros(len(obs),dtype=np.int64)
        for i in range(0,len(idx),8192):
            vals = b[idx[i:i+8192]]@a
            count += (np.abs(vals)>=np.abs(obs)-1e-13).sum(0)
        r[valid],p[valid] = obs.clip(-1,1),count/len(idx)
    return r,p


def adjust(df):
    # 각 분석 전체를 한 검정군으로 설정. 상수인 경우 검정 불가, 계획한 검정 수는 유지.
    p = df.p_raw.fillna(1).to_numpy()
    order = p.argsort()
    m = len(p)
    j = np.arange(1,m+1)
    bh = np.minimum.accumulate((p[order]*m/j)[::-1])[::-1]
    holm = np.maximum.accumulate(p[order]*(m-j+1))
    for name,values in (("BH",bh),("Holm",holm)):
        df["p_"+name] = np.where(df.p_raw.isna(),np.nan,values[order.argsort()].clip(0,1))
        df["reject_"+name] = df["p_"+name]<.05
    df["family_size"] = m
    return df


def correlations(grid,axis="temperature"):
    main = axis=="temperature"
    cols = ALL if main else DYN
    rows=[]
    with threadpool_limits(limits=1):
        for region,g in grid.groupby("region"):
            for metric,q in FIX.items():
                groups = [(q,g[g[Q]==q])] if main else g.groupby(T)
                for fixed,d in groups:
                    for method in ("Pearson","Spearman"):
                        r,p = exact(d[cols],d[metric],method)
                        for col,val,prob in zip(cols,r,p):
                            source = ("static_experiment" if col.startswith("exp_") else
                                      "static_circuit" if col.startswith("model_") else "dynamic_simulation")
                            rows.append(dict(analysis="exploratory_"+axis,region=region,
                                fixed_axis=Q if main else T,fixed_value=fixed,method=method,
                                source=source,physical=col,performance=metric,n=len(d),
                                permutations=factorial(len(d)),coefficient=val,p_raw=prob,
                                status="constant" if np.isnan(val) else "ok"))
    return adjust(pd.DataFrame(rows))


def save(fig,out,name):
    for ext in ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=320,bbox_inches="tight")
    plt.close(fig)


def heat(ax,frame,rows,cols,title):
    mat = frame.pivot(index=rows[0],columns=cols[0],values="coefficient").reindex(index=rows[1],columns=cols[1])
    im=ax.imshow(mat,aspect="auto",vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(cols[1])),cols[1],rotation=35,ha="right")
    ax.set_yticks(range(len(rows[1])),rows[1])
    ax.set_title(title)
    for (i,j),v in np.ndenumerate(mat.to_numpy()):
        ax.text(j,i,f"{v:.2f}" if np.isfinite(v) else "–",ha="center",va="center",
                color="white" if abs(v)>.6 else "black",fontsize=8)
    return im


def plot_all(grid,main,aux,out):
    out.mkdir(exist_ok=True)
    for method in ("Pearson","Spearman"):
        for table,kind,features in [(main,"temperature",ALL),(aux,"q",DYN)]:
            fig,axes=plt.subplots(1,2,figsize=(12,11 if kind=="temperature" else 7),layout="constrained")
            for ax,region in zip(axes,LABEL):
                sub=table[(table.method==method)&(table.region==region)]
                if kind=="temperature":
                    im=heat(ax,sub,("physical",features),("performance",list(FIX)),LABEL[region])
                else:
                    # 보조 분석은 성능별로 별도 그림을 아래에서 작성한다.
                    break
            if kind=="q":
                plt.close(fig)
                for m in FIX:
                    f,aa=plt.subplots(1,2,figsize=(14,6),layout="constrained")
                    for a,reg in zip(aa,LABEL):
                        s=aux[(aux.method==method)&(aux.region==reg)&(aux.performance==m)]
                        im=heat(a,s,("physical",DYN),("fixed_value",sorted(grid[T].unique())),LABEL[reg])
                        a.set_xlabel("Fixed temperature (K)")
                    f.colorbar(im,ax=aa.tolist())
                    f.suptitle(f"Exploratory {method} across six Δt/τ values | {m}")
                    save(f,out,f"q_{method}_{m}")
                continue
            fig.colorbar(im,ax=axes.tolist())
            fig.suptitle(f"Exploratory {method} across temperatures | q = 0.5 for R2_1, 0.1 otherwise")
            save(fig,out,"temperature_"+method)
        fig,axes=plt.subplots(2,4,figsize=(16,7),layout="constrained",sharey=True)
        for row,region in enumerate(LABEL):
            for ax,m in zip(axes[row],FIX):
                s=main[(main.region==region)&(main.method==method)&(main.performance==m)].set_index("physical")
                for j,(label,keys) in enumerate([
                    ("Static exp",["exp_NL_mean","exp_PR_centered","exp_PR_standardized"]),
                    ("Static model",["model_NL_mean","model_PR_centered","model_PR_standardized"]),
                    ("Dynamic",["NL_K100","PR_centered","PR_standardized"])]):
                    ax.bar(np.arange(3)+(j-1)*.25,s.loc[keys,"coefficient"],.24,label=label)
                ax.set(xticks=range(3),xticklabels=["NL","PR(c)","PR(z)"],ylim=(-1.05,1.05),title=f"{region} · {m}")
                ax.axhline(0,color="black",lw=.6)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f"{method} | static vs dynamic (K=100) | exploratory")
        save(fig,out,"compare_"+method)
    for reg in LABEL:
        for m,q in FIX.items():
            d=grid[(grid.region==reg)&(grid[Q]==q)].sort_values(T)
            for group,features in [("dynamic",DYN),("static",ALL[len(DYN):])]:
                fig,axes=plt.subplots(4,4 if group=="dynamic" else 3,figsize=(14,11),layout="constrained")
                for ax,col in zip(axes.flat,features):
                    im=ax.scatter(d[col],d[m],c=d[T],cmap="viridis",s=30)
                    ax.set_title(col,fontsize=10)
                    ax.tick_params(labelsize=8)
                for ax in list(axes.flat)[len(features):]:
                    ax.remove()
                fig.colorbar(im,ax=fig.axes,label="Temperature (K)")
                fig.supylabel(m)
                fig.suptitle(f"Exploratory | {LABEL[reg]} | q={q} | {group} features")
                save(fig,out,f"scatter_{group}_{reg}_{m}")
            fig,axes=plt.subplots(3,2,figsize=(12,9),layout="constrained")
            for ax,cols in zip(axes.flat,[[m],["NL_K7","NL_K100","exp_NL_mean","model_NL_mean"],
                ["PR_centered","PR_standardized","exp_PR_standardized","model_PR_standardized"],
                ["EVR1","EVR2","EVR3"],DYN[7::2],DYN[8::2]]):
                for col in cols:
                    ax.plot(d[T],d[col],"o-",ms=3,label=col)
                ax.legend(fontsize=8,ncol=2)
                ax.grid(alpha=.2)
            fig.supxlabel("Temperature (K)")
            fig.suptitle(f"{m} | {LABEL[reg]} | Δt/τ={q} | seed means")
            save(fig,out,f"trends_{reg}_{m}")


def run(base=BASE,dynamic=None,temperature=None,physical=None):
    base=Path(base)
    paths=[locate(base,"dynamic_properties",FILES,dynamic),
           locate(base,"temperature_sweep",["all_statistics.csv"],temperature),
           locate(base,"physical_relationships",["merged_metrics.csv"],physical)]
    grid=merge_data(*paths)
    out=base/"dynamic_relationships"/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Output:",out,flush=True)
    def csv(d,name):
        d.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    csv(pd.DataFrame(dict(folder=list(map(str,paths)),type=["dynamic","performance","static"])),"inputs")
    csv(grid,"merged_dynamic")
    csv(pd.concat([grid[grid[Q]==q][KEY+["region"]+ALL+[m]].rename(columns={m:"score"}).assign(performance=m)
                   for m,q in FIX.items()]),"fixed_conditions")
    print("Exact permutations: 9! and 6!",flush=True)
    main=correlations(grid)
    aux=correlations(grid,"q")
    csv(main,"temperature_correlations")
    csv(aux,"q_correlations")
    print("Generating PNG/PDF...",flush=True)
    plot_all(grid,main,aux,out/"figures")
    print("Complete:",out)
    return grid,main,aux


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("dynamic","temperature","physical"):
        parser.add_argument("--"+name,type=Path,help="Directory containing the corresponding CSV set")
    run(**vars(parser.parse_args()))
