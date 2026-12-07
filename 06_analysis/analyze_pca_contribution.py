"""STEP 5-4B. Save under NbN_CNT_PRC/06_analysis. Python 3.11.
Normal run: python analyze_pca_contribution.py
Synthetic check without resistance tables: python analyze_pca_contribution.py --self-test
"""
# GPT 활용 기록 (사용자 질문 원문 발췌)
# "training 데이터에서만 PCA를 fit한 후 validation과 test 데이터에는 transform을 적용해줘."
# "Whitening은 적용하지 않고 기존 주성분의 분산 크기를 유지해줘."
# "동일한 seed에서 PC2와 PC3를 순차적으로 추가했을 때의 R² 변화량을 계산하고, 10개 seed에 대한 평균, 표본 표준편차 및 95% 신뢰구간을 구해줘."
# "추가로 동일한 Ridge regularization parameter를 적용했을 때 PC1+PC2+PC3와 기존 6개 출력 채널의 예측 결과가 수치적으로 일치하는지도 검증하고 싶어."
# GPT 반영: train PCA, 기존 100-delay 검증 MSE 선택, seed 짝비교, 공통 λ 검증, CSV/그림/재시작.
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import t
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE.parent/"03_model"),str(BASE)]
import reservoir as res
import nonlinear_task as task
import memory_capacity
import resistance
import dynamic_circuit
import circuit
import data_loader

TASKS = {0.5:(1,), 0.1:(5,10)}
GRID = np.logspace(-12,4,33)
GROUPS = {"PC1":[0],"PC2":[1],"PC3":[2],"PC12":[0,1],"PC123":[0,1,2],"Original":None}
KEY = ["T_K","I_min_mA","I_max_mA","dt_over_tau"]
METRICS = ["R2","MSE","RMSE","NRMSE","pearson_r2"]
ATOL, RTOL = 1e-9, 1e-7
TABLES = ["metrics","spectrum","increments","equivalence","tuning","loadings"]


def train_pca(z):
    """z comes from reservoir.standardize. Preserve relative PC variances."""
    train = z["train"]
    pca = PCA(n_components=6,whiten=False,svd_solver="full").fit(train)
    s = pca.singular_values_
    rank = int(np.sum(s > s[0]*1e-12))
    if rank != 3:
        raise ValueError(f"Expected training rank 3, got {rank}: {s}")
    pc = {k:pca.transform(v) for k,v in z.items()}
    ev = pca.explained_variance_ratio_
    spectrum = pd.DataFrame(dict(component=np.arange(1,7),singular_value=s,
        EVR=ev,cumulative_EVR=ev.cumsum(),rank=rank))
    axes = pd.DataFrame(pca.components_[:3],columns=res.PAIRS)
    axes.insert(0,"component",[1,2,3])
    return pc,spectrum,axes


def evaluate(z,y,delays,grid=GRID):
    """Tune on all 100 delays for each feature set, report only specified delays."""
    for part in res.SPLITS:
        if z[part].shape!=(len(y[part]),6) or not np.isfinite(z[part]).all():
            raise ValueError(f"Invalid states: {part}")
    pc,spec,axes = train_pca(z)
    keep = np.asarray(delays,dtype=int)-1
    results,search,pred = [],[],{}
    for name,cols in GROUPS.items():
        x = z if cols is None else {k:v[:,cols] for k,v in pc.items()}
        model,scores = task.fit_readout(x["train"],y["train"],x["validation"],y["validation"],grid)
        best = int(scores.argmin())
        search.append(pd.DataFrame(dict(features=name,ridge_lambda=grid,val_mse=scores,
                                         selected=np.arange(len(grid))==best)))
        pred[name] = model.predict(x["test"]).reshape(y["test"].shape)
        scores_test = task.metrics(y["test"],pred[name]).iloc[keep]
        results.append(scores_test.assign(features=name,ridge_lambda=model.alpha,
                         val_mse=scores[best],grid_edge=best in (0,len(grid)-1)))
    metrics = pd.concat(results,ignore_index=True)
    # Original is last in GROUPS; obtain its selected lambda explicitly.
    lam = float(metrics.loc[metrics.features=="Original","ridge_lambda"].iloc[0])
    common = Ridge(alpha=lam,solver="svd",fit_intercept=True)
    common.fit(pc["train"][:,:3],y["train"])
    check = common.predict(pc["test"][:,:3]).reshape(y["test"].shape)
    ref = pred["Original"]
    diff = np.abs(check-ref)
    ok = diff <= ATOL+RTOL*np.abs(ref)
    eq = pd.DataFrame(dict(delay=np.arange(1,ref.shape[1]+1),common_lambda=lam,
        max_abs_error=diff.max(0),passed=ok.all(0),atol=ATOL,rtol=RTOL))
    if not ok.all():
        raise ArithmeticError(f"PC123 vs Original mismatch: max={diff.max():.3e}, lambda={lam}")
    r2 = metrics.pivot(index="delay",columns="features",values="R2")
    changes=[]
    for j,prev,new in [(2,"PC1","PC12"),(3,"PC12","PC123")]:
        changes.append(pd.DataFrame(dict(delay=r2.index,component=j,
            EVR=spec.EVR.iloc[j-1],delta_R2=(r2[new]-r2[prev]).to_numpy(),
            previous=prev,added_model=new)))
    return dict(metrics=metrics,spectrum=spec,increments=pd.concat(changes,ignore_index=True),
                equivalence=eq,tuning=pd.concat(search,ignore_index=True),loadings=axes)


def simulate(temp,lo,hi,seed,qs,tasks):
    # Existing generator computes train-only z scores before splitting.
    r = res.build_reservoir(temperature_K=temp,ratios=qs,seed=seed,i_min=lo,i_max=hi,
                            washout=500,train=5000,validation=1000,test=2000)
    _,y = task.product_targets(r["input"],100)
    for q in qs:
        name = f"D_q{float(q)}"
        entry = r["states"][name]
        if list(entry["columns"])!=list(res.PAIRS):
            raise ValueError("Channel order mismatch")
        if not r["metrics"].loc[r["metrics"].model==name,"passed"].all():
            raise ValueError(f"Reservoir validation failed: {name}")
        yield q,evaluate(entry["z"],y,tasks[q])


def summary(df,extra,values,n):
    keys=KEY+extra
    g=df.groupby(keys)
    if not (g.size().eq(n).all() and g.seed.nunique().eq(n).all()):
        raise ValueError("Missing or duplicate seed")
    frames=[]
    for v in values:
        a=g[v].agg(["count","mean","std"]).rename(columns={"count":"n","std":"sample_sd"})
        half=t.ppf(.975,a.n-1)*a.sample_sd/np.sqrt(a.n)
        frames.append(a.assign(metric=v,ci_low=a["mean"]-half,ci_high=a["mean"]+half).reset_index())
    return pd.concat(frames,ignore_index=True)


def write(df,path):
    tmp=path.with_suffix(".tmp")
    df.to_csv(tmp,index=False,encoding="utf-8-sig")
    tmp.replace(path)


def draw(stats,out,tasks):
    out.mkdir(exist_ok=True)
    ranges=list(stats["metrics"].groupby(["I_min_mA","I_max_mA"]).groups)
    cases=[(q,k) for q,ks in tasks.items() for k in ks]
    colors=["#225ea8","#dd6323","#008878","#8654ab","#b32b52","#303941"]
    for kind in ["EVR","cumulative_EVR","R2","delta_R2","association"]:
        spectrum=kind in ("EVR","cumulative_EVR")
        rows=[(q,None) for q in tasks] if spectrum else cases
        fig,axes=plt.subplots(len(rows),len(ranges),squeeze=False,layout="constrained",
                              figsize=(6.7*len(ranges),3.9*len(rows)))
        for i,(q,k) in enumerate(rows):
            for j,(lo,hi) in enumerate(ranges):
                ax=axes[i,j]
                table="spectrum" if spectrum else ("metrics" if kind=="R2" else "increments")
                d=stats[table]
                d=d[(d.I_min_mA==lo)&(d.I_max_mA==hi)&(d.dt_over_tau==q)]
                if not spectrum:
                    d=d[d.delay==k]
                ax.set_title(f"{lo:g}–{hi:g} mA   |   Δt/τ = {q:g}"+("" if spectrum else f"   |   k = {k}"))
                ax.grid(alpha=.18)
                if kind=="association":
                    wide=d.pivot(index=["T_K","component"],columns="metric",values="mean").reset_index()
                    for c,marker in [(2,"o"),(3,"^")]:
                        h=wide[wide.component==c]
                        im=ax.scatter(h.EVR,h.delta_R2,c=h.T_K,cmap="viridis",vmin=2,vmax=6,
                                      marker=marker,s=45,label=f"PC{c}")
                    ax.set(xscale="log",xlabel="Training EVR (fraction)",ylabel="Mean ΔR²")
                    ax.axhline(0,lw=.7,color="gray")
                    fig.colorbar(im,ax=ax,label="Temperature (K)")
                else:
                    d=d[d.metric==kind]
                    groups=list(GROUPS) if kind=="R2" else ([1,2,3] if spectrum else [2,3])
                    for num,g in enumerate(groups):
                        h=d[d.features==g] if kind=="R2" else d[d.component==g]
                        h=h.sort_values("T_K")
                        label=g if kind=="R2" else f"PC{g}"
                        ax.errorbar(h.T_K,h["mean"],yerr=np.maximum(0,h.ci_high-h["mean"]),
                                    label=label,color=colors[num],lw=1.5,capsize=2,ms=4,
                                    marker="o" if g!="Original" else "x",
                                    ls="--" if g=="Original" else "-")
                    ax.set(xlabel="Temperature (K)",ylabel=kind)
                    if kind=="EVR":
                        ax.set_yscale("log" if (d.ci_low>0).all() else "linear")
                    if kind=="delta_R2":
                        ax.axhline(0,lw=.7,color="gray")
                ax.legend(fontsize=8,ncol=3)
        fig.suptitle({"EVR":"Training variance by component","cumulative_EVR":"Cumulative training variance",
            "R2":"Delayed product | test R²","delta_R2":"Paired gain from adding each component",
            "association":"Training variance and paired test gain"}[kind]+
            (" | seed means" if kind=="association" else " | seed mean and 95% t interval"))
        for ext in ["png","pdf"]:
            fig.savefig(out/f"{kind}.{ext}",dpi=320,bbox_inches="tight")
        plt.close(fig)


def collect(paths,n,out,tasks):
    stats={}
    for name in TABLES:
        df=pd.concat([pd.read_csv(p/(name+".csv")) for p in paths],ignore_index=True)
        write(df,out/(name+"_seeds.csv"))
        if name=="equivalence" and not df.passed.all():
            raise ArithmeticError("Equivalence check failed")
        if name in ("metrics","increments","spectrum"):
            keys,vals={"metrics":(["delay","features"],METRICS),
                       "increments":(["delay","component"],["delta_R2","EVR"]),
                       "spectrum":(["component"],["EVR","cumulative_EVR","singular_value"])}[name]
            stats[name]=summary(df,keys,vals,n)
            write(stats[name],out/(name+"_statistics.csv"))
    draw(stats,out/"figures",tasks)
    return stats


def signature(config):
    h=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
    for mod in (res,task,memory_capacity,circuit,dynamic_circuit,resistance,data_loader):
        h.update(Path(mod.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    for key,frame in sorted(resistance._tables().items()):
        h.update(str((key,list(frame.columns))).encode())
        h.update(frame.to_numpy(float).tobytes())
    return h.hexdigest()[:16]


def clock(s):
    m,s=divmod(round(s),60)
    return f"{m//60:02}:{m%60:02}:{s:02}"


def run(temps=tuple(np.arange(2.,6.01,.5)),ranges=((.01,1.5),(.01,3.)),
        seeds=tuple(range(10)),tasks=TASKS,output=BASE/"pca_contribution"):
    temps=list(map(float,temps))
    seeds=list(map(int,seeds))
    ranges=[tuple(map(float,r)) for r in ranges]
    tasks={float(q):list(map(int,ks)) for q,ks in tasks.items()}
    if len(seeds)<2 or any(not a or len(set(a))!=len(a) for a in [temps,seeds,ranges,*tasks.values()]):
        raise ValueError("Check unique conditions and seed count")
    if not tasks or any(not 1<=k<=100 for ks in tasks.values() for k in ks):
        raise ValueError("Delay must be 1..100")
    cfg=dict(temps=temps,ranges=ranges,seeds=seeds,tasks=tasks,grid=GRID.tolist(),
             sizes=[500,5000,1000,2000],sklearn=sklearn.__version__,numpy=np.__version__)
    root=Path(output)/signature(cfg)
    root.mkdir(parents=True,exist_ok=True)
    jobs={}
    for T in temps:
        for lo,hi in ranges:
            for seed in seeds:
                jobs[T,lo,hi,seed]={q:root/"cache"/f"T{T}_I{lo}-{hi}_seed{seed}_q{q}" for q in tasks}
    paths=[p for job in jobs.values() for p in job.values()]
    def ready(p):
        return (p/"done").exists() and all((p/(name+".csv")).is_file() for name in TABLES)
    total=len(paths)
    done=sum(map(ready,paths))
    initial=done
    start=time.monotonic()
    print(root, f"| cached {done}/{total}",flush=True)
    with threadpool_limits(limits=1):
        for (T,lo,hi,seed),job in jobs.items():
            qs=tuple(q for q,p in job.items() if not ready(p))
            if not qs:
                continue
            for q,tables in simulate(T,lo,hi,seed,qs,tasks):
                p=job[q]
                p.mkdir(parents=True,exist_ok=True)
                (p/"done").unlink(missing_ok=True)
                for name,df in tables.items():
                    write(df.assign(T_K=T,I_min_mA=lo,I_max_mA=hi,seed=seed,dt_over_tau=q),p/(name+".csv"))
                (p/"done").touch()
                done+=1
                elapsed=time.monotonic()-start
                print(f"{done}/{total} ({100*done/total:.1f}%) T={T} Imax={hi} seed={seed} q={q} |",
                      clock(elapsed),"ETA",clock(elapsed*(total-done)/(done-initial)),flush=True)
    out=root/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    (out/"settings.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print("Saving CSV and figures:",out,flush=True)
    collect(paths,len(seeds),out,tasks)
    print("Complete:",out,clock(time.monotonic()-start))
    return out


def self_test():
    """Synthetic four potentials, three independent voltage directions."""
    rng=np.random.default_rng(12)
    u=rng.uniform(-1,1,8500)
    labels=np.repeat(["washout",*res.SPLITS],[500,5000,1000,2000])
    df=pd.DataFrame(dict(u=u,step=np.arange(1,len(u)+1),split=labels))
    idx,y=task.product_targets(df,100)
    a,b,c=u,u*np.roll(u,1),np.roll(u,5)
    raw=np.column_stack([a-b,a-c,a,c-b,b,c])
    scaled,_,_=res.standardize(raw,labels=="train")
    z={k:scaled[v] for k,v in idx.items()}
    with threadpool_limits(limits=1):
        tables=evaluate(z,y,(1,5,10))
    m=tables["metrics"]
    assert m[(m.features=="PC123")&(m.delay==1)].R2.iloc[0]>.99
    assert tables["equivalence"].passed.all()
    s=tables["spectrum"]
    np.testing.assert_allclose(s.cumulative_EVR.iloc[2],1)
    assert len(tables["increments"])==6
    print("PASS | synthetic PCA, 100-delay Ridge, paired increments, common lambda")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test() if args.self_test else run()
