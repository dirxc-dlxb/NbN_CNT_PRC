"""NbN–CNT | Dynamic properties. Run from 06_analysis. No task readout refit.
Stenning et al., Nat. Commun. 15, 7377 (2024), doi:10.1038/s41467-024-50633-1.
K=7 adapts their history definition. K=100 and held-out OLS are project choices.
"""
# 실제 GPT 요청 원문 발췌
# "기존에 저장된 State Matrix가 있다면 불러오고, 없다면 reservoir.py의 함수를 재사용해서 동일한 입력 신호와 동적 State Matrix를 생성해줘."
# "Test R²가 음수인 경우에도 값을 임의로 제한하지 않고 별도로 표시해줘."
# "표준화에는 training 데이터에서 계산한 평균과 표준편차만 사용하고, 등가회로의 출력 전압으로 구성된 State Matrix의 rank가 3 이하인지 검증해줘."
# GPT 반영: 상태 재사용, 지연 정렬, 회귀, SVD, 상관, seed 통계, 시각화 및 재시작 구현.
from pathlib import Path
import sys, json, time, hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/d) for d in ("03_model","04_tests","06_analysis")]
import temperature_sweep as sweep
import reservoir as res

P = res.PAIRS
KEY = ["T_K","I_min_mA","I_max_mA","dt_over_tau"]
OUT = ROOT/"06_analysis"/"dynamic_properties"
SIZES = (500,5000,1000,2000)


def inventory(root):
    index = {}
    for path in sorted(Path(root).rglob("states.npz")):
        cfg = path.with_name("config.json")
        if not cfg.exists():
            continue
        try:
            d = json.loads(cfg.read_text(encoding="utf-8-sig"))
            if tuple(d[k] for k in ("washout","train","validation","test")) != SIZES:
                continue
            for q in d["ratios"]:
                key = tuple(d[k] for k in ("temperature_K","i_min","i_max","seed")) + (float(q),)
                index.setdefault(key, []).append(path)
        except (ValueError, KeyError, TypeError):
            print("메타데이터 확인 필요", cfg)
    return index


def load_states(cfg, seed, ratios, index):
    T, lo, hi = (cfg[k] for k in ("temperature_K","i_min","i_max"))
    u, current = res.generate_input(sum(SIZES), seed, lo, hi)
    found, sources = {}, {}
    for q in ratios:
        name = f"D_q{float(q)}"
        for path in index.get((T,lo,hi,seed,q), []):
            try:
                inp = path.with_name("inputs.csv")
                if inp.exists():
                    df = pd.read_csv(inp)
                    np.testing.assert_allclose(df[["u","I_mA"]], np.c_[u,current], atol=1e-14, rtol=1e-13)
                    np.testing.assert_array_equal(df.split, np.repeat(("washout",*res.SPLITS), SIZES))
                    np.testing.assert_array_equal(df.step,np.arange(1,len(u)+1))
                with np.load(path, allow_pickle=False) as z:
                    if z[name+"_columns"].tolist() != P:
                        raise ValueError("channel order")
                    parts = [z[name+"_raw_"+s] for s in res.SPLITS]
                    if any(x.shape!=(n,6) or not np.isfinite(x).all() for x,n in zip(parts,SIZES[1:])):
                        raise ValueError("state matrix")
                    found[q] = np.vstack(parts)
                    sources[q] = str(path)
                break
            except (AssertionError, KeyError, ValueError, OSError) as e:
                print("캐시 제외",path,str(e)[:100])
    missing = tuple(q for q in ratios if q not in found)
    if missing:
        r = res.build_reservoir(**dict(cfg,ratios=missing),seed=seed)
        np.testing.assert_array_equal(r["input"].u,u)
        for q in missing:
            raw = r["states"][f"D_q{float(q)}"]["raw"]
            found[q] = np.vstack([raw[s] for s in res.SPLITS])
            sources[q] = "reservoir.build_reservoir"
    return u, found, sources


def history(u):
    # 행 0은 washout 직후. test 첫 행은 validation의 끝을 과거로 사용한다.
    return np.lib.stride_tricks.sliding_window_view(u,101)[SIZES[0]-100:,::-1].copy()


def spectrum(x):
    s = np.linalg.svd(x,compute_uv=False)
    rank = int((s > s[0]*1e-12).sum())
    if rank > 3:
        raise ValueError(f"rank={rank} > 3, singular values={s}")
    ev = (s/s[0])**2 if s[0] else np.full(6,np.nan)
    ev /= ev.sum()
    out = dict(rank=rank, PR=1/np.sum(ev**2))
    for j,(v,p) in enumerate(zip(s,ev),1):
        out[f"s{j}"],out[f"EVR{j}"] = v,p
    return out


def analyze(u, y):
    x = history(u)
    if x.shape!=(8000,101) or y.shape!=(8000,6) or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("입력 또는 전압 배열 오류")
    a,b = slice(0,5000),slice(6000,None)
    nl,dim = [],[]
    yy = y[b]-y[b].mean(0)
    sst = (yy**2).sum(0)
    if np.any(np.ptp(y[b],axis=0)==0) or np.any(y[a].std(0)==0):
        raise ValueError("상수 채널의 NL 또는 표준화 정의 불가")
    for k in (7,100):
        h = x[:,:k+1]
        fit = LinearRegression().fit(h[a],y[a])
        error = y[b]-fit.predict(h[b])
        values = (error**2).sum(0)/sst
        for pair,v in zip(P+["mean6"],[*values,values.mean()]):
            nl.append(dict(history_k=k,pair=pair,NL=v,R2=1-v,negative_R2=bool(v>1)))
    # SVD는 test 자체의 공분산을 기술한다. z 변환 계수는 train에서만 추정한다.
    z = (y-y[a].mean(0))/y[a].std(0)
    for split,sl in zip(res.SPLITS,(a,slice(5000,6000),b)):
        for mode,m in (("centered",y[sl]),("standardized",z[sl])):
            dim.append(dict(split=split,mode=mode,**spectrum(m-m.mean(0))))
    xx = x[b]-x[b].mean(0)
    r = (yy.T@xx)/np.sqrt(sst[:,None]*(xx**2).sum(0))
    corr = pd.DataFrame(dict(pair=np.repeat(P,101),delay=np.tile(np.arange(101),6),
                             pearson=r.ravel(),pearson_sq=r.ravel()**2))
    return dict(nl=pd.DataFrame(nl),svd=pd.DataFrame(dim),correlation=corr)


GROUPS = dict(nl=["history_k","pair"],svd=["split","mode"],correlation=["pair","delay"])


def summarize(df, kind, n):
    keys = KEY+GROUPS[kind]
    g = df.groupby(keys)
    if not (g.seed.nunique().eq(n).all() and g.size().eq(n).all()):
        raise ValueError("seed 누락 또는 중복")
    cols = [c for c in df if c not in keys+["seed","source"]]
    means,sd = g[cols].mean(),g[cols].std(ddof=1)
    half = t.ppf(.975,n-1)*sd/np.sqrt(n)
    out = pd.concat([d.add_suffix(s) for d,s in zip(
        (means,sd,means-half,means+half),("_mean","_sd","_ci_low","_ci_high"))],axis=1)
    return out.assign(n=n).reset_index()


def savefig(fig, folder, name):
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{name}.{ext}",dpi=320,bbox_inches="tight")
    plt.close(fig)


def plots(stats,folder):
    folder.mkdir(exist_ok=True)
    nl = stats["nl"].query("pair=='mean6'")
    sv = stats["svd"].query("split=='test'")
    panels = [(f"NL | K={k}",nl[nl.history_k==k],"NL") for k in (7,100)]
    panels += [(f"PR | {m}",sv[sv["mode"]==m],"PR") for m in ("centered","standardized")]
    for title,d,v in panels:
        ranges = list(d.groupby(KEY[1:3]))
        f,ax = plt.subplots(1,len(ranges),figsize=(6*len(ranges),5),squeeze=False,layout="constrained")
        g,bx = plt.subplots(1,len(ranges),figsize=(6*len(ranges),5),squeeze=False,layout="constrained",sharey=True)
        for j,((lo,hi),sub) in enumerate(ranges):
            a,b = ax[0,j],bx[0,j]
            mat = sub.pivot(index="T_K",columns="dt_over_tau",values=v+"_mean")
            im = a.imshow(mat,aspect="auto",origin="lower",vmin=d[v+"_mean"].min(),vmax=d[v+"_mean"].max())
            a.set_xticks(range(len(mat.columns)),[f"{q:g}" for q in mat.columns])
            a.set_yticks(range(len(mat)),mat.index)
            a.set(xlabel="Δt/τ",ylabel="Temperature (K)")
            for q,h in sub.groupby("dt_over_tau"):
                b.errorbar(h.T_K,h[v+"_mean"],yerr=h[v+"_ci_high"]-h[v+"_mean"],
                           marker="o",ms=3,capsize=2,label=f"{q:g}")
            b.set(xlabel="Temperature (K)",ylabel=v)
            b.legend(title="Δt/τ",ncol=2,fontsize=8)
            for c in (a,b):
                c.set_title(f"{title}  ·  {lo:g}–{hi:g} mA")
        f.colorbar(im,ax=ax.ravel().tolist(),label="Seed mean")
        stem = title.replace(" | ","_").replace("=","")
        savefig(f,folder,"map_"+stem)
        savefig(g,folder,"temperature_"+stem)
    for (lo,hi,q),sub in stats["correlation"].groupby(KEY[1:]):
        fig,axes = plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True,layout="constrained")
        for p,a in zip(P,axes.flat):
            for temp,h in sub[sub.pair==p].groupby("T_K"):
                a.plot(h.delay,h.pearson_mean,color=plt.cm.rainbow_r((temp-2)/4),label=f"{temp:g} K")
            a.set(title=p,xscale="symlog",xlim=(0,100),ylim=(-1.03,1.03))
            a.set_xticks([0,1,5,10,30,100],["0","1","5","10","30","100"])
            a.axhline(0,color="gray",lw=.5)
        fig.supxlabel("Delay (steps)")
        fig.supylabel("Mean Pearson r")
        fig.suptitle(f"{lo:g}–{hi:g} mA   |   Δt/τ = {q:g}")
        axes.flat[-1].legend(ncol=3,fontsize=7,loc="lower right")
        savefig(fig,folder,f"delay_{lo:g}_{hi:g}_q{q:g}")


def run(temps=sweep.TEMPS,ranges=sweep.RANGES,seeds=sweep.SEEDS,
        ratios=res.RATIOS,root=ROOT,output=OUT):
    seeds,ratios = tuple(seeds),tuple(map(float,ratios))
    if len(set(seeds))!=len(seeds) or len(seeds)<2 or len(set(ratios))!=len(ratios):
        raise ValueError("seed 또는 q 설정 확인")
    started = time.monotonic()
    index = inventory(root)
    meta = dict(temps=list(map(float,temps)),ranges=ranges,seeds=seeds,ratios=ratios,
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                sweep=hashlib.sha256(Path(sweep.__file__).read_bytes()).hexdigest())
    out = Path(output)/sweep.vr.fingerprint(meta)
    cache = out/"checkpoints"
    cache.mkdir(parents=True,exist_ok=True)
    (out/"settings.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    jobs = []
    for T in temps:
        for lo,hi in ranges:
            cfg,_ = sweep.condition(T,lo,hi,seeds)
            for seed in seeds:
                for q in ratios:
                    path = cache/f"T{T:g}_{lo:g}_{hi:g}_seed{seed}_q{q:g}"
                    jobs.append((cfg,seed,q,path))
    todo = [job for job in jobs if not (job[-1]/"done").exists()]
    print(out, "| 완료",len(jobs)-len(todo),"/",len(jobs),flush=True)
    last = None
    with threadpool_limits(limits=1):
        for i,(cfg,seed,q,path) in enumerate(todo,1):
            T,lo,hi = (cfg[k] for k in ("temperature_K","i_min","i_max"))
            key = (T,lo,hi,seed)
            if key!=last:
                qs = [r for c,s,r,_ in todo if c==cfg and s==seed]
                u,ys,src = load_states(cfg,seed,qs,index)
                last = key
            path.mkdir(exist_ok=True)
            for kind,df in analyze(u,ys[q]).items():
                df = df.assign(**dict(zip(KEY,(T,lo,hi,q))),seed=seed)
                if kind=="nl":
                    df["source"] = src[q]
                sweep.vr.write_csv(df,path/(kind+".csv"))
            (path/"done").touch()
            elapsed = time.monotonic()-started
            done = len(jobs)-len(todo)+i
            print(f"{done}/{len(jobs)} ({100*done/len(jobs):.1f}%) T={T:g} Imax={hi:g} seed={seed} q={q:g}",
                  "경과",sweep.clock(elapsed),"계산 ETA",sweep.clock(elapsed*(len(todo)-i)/i),flush=True)
    stats = {}
    for kind in GROUPS:
        d = pd.concat([pd.read_csv(path/(kind+".csv")) for *_,path in jobs],ignore_index=True)
        stats[kind] = summarize(d,kind,len(seeds))
        sweep.vr.write_csv(d,out/f"{kind}_seeds.csv")
        sweep.vr.write_csv(stats[kind],out/f"{kind}_statistics.csv")
        if kind=="nl":
            sweep.vr.write_csv(d[d.negative_R2],out/"negative_R2.csv")
    print("통계 완료 | 그래프 생성 중",flush=True)
    plots(stats,out/"figures")
    print("완료",out,sweep.clock(time.monotonic()-started))
    return out


if __name__=="__main__":
    run()
