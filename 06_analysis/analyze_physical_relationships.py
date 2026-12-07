"""STEP 5-1. Exploratory temperature associations and paired current-range effects."""
# GPT 활용 기록 | GPT 초안 검토 후 사용자가 입력한 실제 질문
# 앞서 analyze_nonlinearity.py, analyze_dimensionality.py, temperature_sweep.py를 이용해서 NbN–CNT 네트워크의 정적 비선형성, 유효 차원 및 온도별 Reservoir Computing 성능을 계산했어.
#
# 기존 결과에서 정적 비선형성과 유효 차원은 주로 2~3 K에서 높은 값을 보였는데, 실제 동적 모델의 계산 성능은 4.5 K 부근에서 가장 높은 값이 나타났어.
#
# 이러한 차이를 분석하기 위해 기존 nonlinearity_metrics.csv, dimensionality_metrics.csv, all_statistics.csv, fixed_conditions.csv를 불러와 온도와 전류 범위를 기준으로 데이터를 통합하고 싶어.
#
# 각 온도에서 6개 전극쌍의 평균 비선형성, 최대 비선형성, V32와 V24의 비선형성, centered 및 standardized Participation Ratio를 계산하고 기존 실험 데이터와 등가회로 계산 결과를 구분해줘.
#
# PRC 성능은 기존에 선정한 dt/tau=0.5의 Delay 1 R², dt/tau=0.1의 Delay 5와 Delay 10 R², dt/tau=0.1의 Linear Memory Capacity를 사용해줘.
#
# 각 물리량과 PRC 성능 사이의 Pearson 및 Spearman correlation coefficient를 계산하고, 온도 조건이 9개뿐이라는 점을 고려해서 p-value와 표본 수를 함께 기록해줘. 여러 상관관계를 동시에 비교하므로 다중 비교 보정 결과도 구분해서 저장해줘.
#
# matplotlib을 이용해서 온도에 따른 정적 비선형성, 유효 차원, PRC 성능을 비교하는 그래프와 각 물리량에 대한 scatter plot 및 correlation heatmap을 생성해줘.
#
# 저전류 영역과 전체 전류 영역을 구분하고, 동일 온도에서의 성능 차이는 기존 seed별 결과를 이용한 paired difference와 95% 신뢰구간으로 분석해줘.
#
# 상관관계가 인과관계를 의미하지 않는다는 점을 고려해서 결과를 탐색적 분석으로 구분하고 모든 결과를 CSV, PNG, PDF로 저장해줘.
#
# 이후 후속 연구에서도 사용할 수 있도록 analyze_physical_relationships.py라는 별도의 파일로 함수 형태로 구현해줘.

from pathlib import Path
from datetime import datetime
from functools import lru_cache
from itertools import permutations
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
TEMPS = np.arange(2, 6.1, .5)
REG = {"low": 1.5, "full": 3.0}
SRC = {"exp":"Experiment", "model":"Static circuit"}
PAIRS = ["V12","V13","V14","V32","V24","V34"]
X = ["NL_mean","NL_max","NL_V32","NL_V24","PR_centered","PR_standardized"]
Y = {"R2_1":.5, "R2_5":.1, "R2_10":.1, "MC_total":.1}
LABEL = ["R² k=1 · q=.5","R² k=5 · q=.1","R² k=10 · q=.1","Linear MC · q=.1"]
KEY = ["region","T_K"]
FILES = ("all_statistics.csv","fixed_conditions.csv","seed_metrics.csv")


def locate(base):
    """가장 최근에 통합 CSV 세 개가 모두 저장된 실행 폴더."""
    for path in sorted((base/"temperature_sweep").glob("run_*"),reverse=True):
        if all((path/f).is_file() for f in FILES):
            return path
    raise FileNotFoundError("temperature_sweep/run_*/ 아래 통합 CSV 3개 필요. --sweep 경로를 확인하세요.")


def read(path):
    return pd.read_csv(path,encoding="utf-8-sig",float_precision="round_trip")


def static_table(nl,dim):
    # GPT 반영: 온도, 전류 범위, 정적 데이터 출처를 분리한다.
    keys = KEY+["source"]
    expected = pd.MultiIndex.from_product([REG,TEMPS,SRC],names=keys)
    if not (nl.I_max_mA.eq(nl.region.map(REG)) & nl.I_min_mA.eq(.01)).all():
        raise ValueError("NL의 전류 범위가 low/full 정의와 다릅니다.")
    for a in (nl,dim):
        if not a.n.eq(a.region.map({"low":150,"full":300})).all():
            raise ValueError("정적 데이터의 전류점 수를 확인하세요.")
    if len(nl)!=len(expected)*6 or len(dim)!=len(expected)*2:
        raise ValueError("정적 데이터 조건 수 오류")
    a=nl.pivot(index=keys,columns="pair",values="NL").reindex(expected)[PAIRS]
    b=dim.pivot(index=keys,columns="mode",values="D_eff").reindex(expected)
    if not np.isfinite(a.to_numpy()).all() or not np.isfinite(b.to_numpy()).all():
        raise ValueError("정적 지표에 누락 또는 비유한 값이 있어 분석을 중지합니다.")
    return pd.DataFrame(dict(NL_mean=a.mean(axis=1),NL_max=a.max(axis=1),
        NL_V32=a.V32,NL_V24=a.V24,PR_centered=b.centered,
        PR_standardized=b.standardized)).reset_index()


def ranges(df):
    a=df.copy()
    a["region"]=a.I_max_mA.map({v:k for k,v in REG.items()})
    if a.region.isna().any() or not a.I_min_mA.eq(.01).all():
        raise ValueError("전류 범위 불일치")
    return a


def performance(all_stats,fixed,seeds):
    """GPT 반영: D 고정 조건만 사용. seed 평균을 두 통합표와 대조."""
    data=ranges(all_stats)
    fix=ranges(fixed)
    raw=ranges(seeds)
    idx=pd.MultiIndex.from_product([REG,TEMPS],names=KEY)
    out=pd.DataFrame(index=idx)
    diffs,summary=[],[]
    seed_set=sorted(raw.seed.unique())
    if len(seed_set)<2 or raw.seed.isna().any():
        raise ValueError("유효한 공통 seed가 두 개 이상 필요합니다.")
    for metric,q in Y.items():
        def pick(df):
            mask=(df.series=="D") & df.metric.eq(metric) & df.dt_over_tau.eq(q)
            return df[mask].set_index(KEY).reindex(idx)
        a=pick(data)
        if metric.startswith("R2"):
            b=pick(fix)
            if not b.delay.eq(int(metric.split("_")[1])).all():
                raise ValueError("고정 지연 오류")
            for col in ["mean","n","ci_low","ci_high"]:
                np.testing.assert_allclose(a[col],b[col],rtol=1e-9,atol=1e-12,equal_nan=False)
            a=b
        s=raw[(raw.case=="D") & raw.dt_over_tau.eq(q)]
        w=s.pivot(index=KEY,columns="seed",values=metric).reindex(index=idx,columns=seed_set)
        if not np.isfinite(w.to_numpy()).all() or not a.n.eq(len(seed_set)).all():
            raise ValueError(f"{metric}: 온도·구간별 seed 쌍이 불완전합니다.")
        np.testing.assert_allclose(w.mean(axis=1),a["mean"],atol=1e-12,rtol=1e-9)
        out[metric]=a["mean"]
        for col in ("ci_low","ci_high"):
            out[metric+"_"+col]=a[col]
        # 두 독립 CI를 빼지 않고 같은 온도와 seed에서 저전류−전체 전류를 먼저 계산한다.
        for temp in TEMPS:
            low=w.loc[("low",temp)].to_numpy()
            full=w.loc[("full",temp)].to_numpy()
            delta=low-full
            n=len(delta)
            sd=delta.std(ddof=1)
            half=t.ppf(.975,n-1)*sd/np.sqrt(n)
            info=dict(T_K=temp,metric=metric,dt_over_tau=q)
            diffs.append(pd.DataFrame(dict(**info,seed=seed_set,low=low,full=full,low_minus_full=delta)))
            summary.append(dict(**info,n=n,mean_diff=delta.mean(),sample_sd=sd,
                                ci_low=delta.mean()-half,ci_high=delta.mean()+half))
    return out.reset_index(),pd.concat(diffs,ignore_index=True),pd.DataFrame(summary)


@lru_cache(maxsize=1)
def orders(n):
    return np.array(list(permutations(range(n))),dtype=np.int16)


def adjust(p):
    """전체 검정군에서 BH와 Holm을 각각 적용. 미정의 검정은 보정 시 p=1로 예약."""
    p=np.asarray(p,float)
    ok=np.isfinite(p)
    a=np.where(ok,p,1.)
    i=np.argsort(a)
    rank=np.arange(1,len(p)+1)
    bh=np.minimum.accumulate((a[i]*len(p)/rank)[::-1])[::-1]
    holm=np.maximum.accumulate(a[i]*(len(p)+1-rank))
    return tuple(np.where(ok,np.minimum(v[np.argsort(i)],1.),np.nan) for v in (bh,holm))


def associations(merged):
    # GPT 반영: n=9 온도 단위. 절댓값 양측 순열검정, 9!개 순열에 원래 순서 포함.
    # 온도 라벨의 교환 가능성을 가정한 탐색용 p값이다. 시드를 표본으로 늘리지 않는다.
    rows=[]
    with threadpool_limits(limits=1):
        for (region,source),g in merged.groupby(["region","source"]):
            g=g.sort_values("T_K")
            np.testing.assert_array_equal(g.T_K,TEMPS)
            for method in ("Pearson","Spearman"):
                z=g[X+list(Y)].to_numpy(float)
                if method=="Spearman":
                    z=rankdata(z,axis=0,method="average")
                valid=np.ptp(z,axis=0)>0
                z-=z.mean(axis=0)
                z/=np.where(valid,np.linalg.norm(z,axis=0),1)
                xs,ys=z[:,:len(X)],z[:,len(X):]
                observed=xs.T@ys
                counts=np.zeros_like(observed,dtype=int)
                perm=orders(len(g))
                for start in range(0,len(perm),4096):
                    block=ys[perm[start:start+4096]]
                    counts+=(np.abs(xs.T@block)>=np.abs(observed)-1e-12).sum(axis=0)
                for i,x in enumerate(X):
                    for j,y in enumerate(Y):
                        ok=valid[i] and valid[len(X)+j]
                        rows.append(dict(region=region,source=source,method=method,physical=x,
                            performance=y,dt_over_tau=Y[y],n=len(g),permutations=len(perm),
                            coefficient=np.clip(observed[i,j],-1,1) if ok else np.nan,
                            p_raw=counts[i,j]/len(perm) if ok else np.nan))
    c=pd.DataFrame(rows)
    c["p_BH"],c["p_Holm"]=adjust(c.p_raw)
    for col in ("p_raw","p_BH","p_Holm"):
        c[col+"_lt_05"]=c[col]<.05
    c["family_size"]=len(c)
    return c


def save(fig,path):
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext),dpi=300,bbox_inches="tight")
    plt.close(fig)


def figures(merged,perf,corr,paired,out):
    out.mkdir(parents=True,exist_ok=True)
    for region,upper in REG.items():
        g=merged[merged.region==region]
        p=perf[perf.region==region]
        title=f"Exploratory   |   0.01–{upper:.2f} mA"
        fig,axes=plt.subplots(5,2,figsize=(12,14),layout="constrained")
        fig.suptitle(title+"   |   Static descriptors and dynamic model D")
        for ax,x in zip(axes.flat,X):
            for src,label in SRC.items():
                a=g[g.source==src]
                ax.plot(a.T_K,a[x],"o-" if src=="exp" else "s--",label=label,mfc="none")
            ax.set_title(x)
        axes[0,0].legend(fontsize=8)
        for ax,y,label in zip(axes.ravel()[6:],Y,LABEL):
            ax.errorbar(p.T_K,p[y],yerr=[p[y]-p[y+"_ci_low"],p[y+"_ci_high"]-p[y]],
                        fmt="o-",capsize=3,color="#08665c")
            ax.set_title(label+" · D, 95% CI")
        for ax in axes.flat:
            ax.set_xlabel("Temperature (K)")
            ax.grid(alpha=.2)
        save(fig,out/("temperature_"+region))
        for src,label in SRC.items():
            a=g[g.source==src]
            fig,axes=plt.subplots(6,4,figsize=(15,17),layout="constrained")
            fig.suptitle(title+"   |   "+label+" vs. dynamic performance")
            for i,x in enumerate(X):
                for j,y in enumerate(Y):
                    ax=axes[i,j]
                    sc=ax.scatter(a[x],a[y],c=a.T_K,cmap="viridis",vmin=2,vmax=6,s=45)
                    ax.set_xlabel(x)
                    if i==0:
                        ax.set_title(LABEL[j])
                    ax.grid(alpha=.18)
                    ax.tick_params(labelsize=8)
            fig.colorbar(sc,ax=axes.ravel().tolist(),label="Temperature (K)",shrink=.65)
            save(fig,out/f"scatter_{region}_{src}")
    for method in ("Pearson","Spearman"):
        fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
        fig.suptitle(method+"   |   Exploratory · n=9   |   * BH-adjusted p < 0.05")
        for ax,((region,upper),(src,label)) in zip(axes.flat,((r,s) for r in REG.items() for s in SRC.items())):
            sub=corr[(corr.region==region)&(corr.source==src)&(corr.method==method)]
            def matrix(key):
                return sub.pivot(index="physical",columns="performance",values=key).loc[X,list(Y)].to_numpy()
            a=matrix("coefficient")
            sig=matrix("p_BH_lt_05")
            im=ax.imshow(a,vmin=-1,vmax=1,cmap="RdBu_r",aspect="auto")
            for (i,j),v in np.ndenumerate(a):
                ax.text(j,i,(f"{v:.2f}" if np.isfinite(v) else "NA")+("*" if sig[i,j] else ""),
                        ha="center",va="center",color="white" if abs(v)>.6 else "black")
            ax.set_xticks(range(4),LABEL,rotation=15,ha="right",fontsize=8)
            ax.set_yticks(range(6),X)
            ax.set_title(f"{label} · 0.01–{upper:.2f} mA")
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.8)
        save(fig,out/("heatmap_"+method))
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    fig.suptitle("Dynamic model D   |   Low − full   |   Paired seed means and pointwise 95% t CI")
    for ax,y,label in zip(axes.flat,Y,LABEL):
        b=paired[paired.metric==y]
        ax.axhline(0,color="0.45",ls="--")
        ax.errorbar(b.T_K,b.mean_diff,yerr=b.ci_high-b.mean_diff,fmt="o-",capsize=3)
        ax.set(title=label,xlabel="Temperature (K)",ylabel="Low − full")
        ax.grid(alpha=.2)
    save(fig,out/"paired_ranges")


def main(base=BASE,sweep=None,output=None):
    base=Path(base)
    folder=locate(base) if sweep is None else Path(sweep)
    print("사용할 온도 비교 결과",folder,flush=True)
    static=static_table(read(base/"nonlinearity_metrics.csv"),read(base/"dimensionality_metrics.csv"))
    perf,delta,paired=performance(*(read(folder/f) for f in FILES))
    merged=static.merge(perf,on=KEY,validate="many_to_one")
    corr=associations(merged)
    out=(Path(output) if output else base/"physical_relationships")/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    tables=dict(merged_metrics=merged,performance=perf,correlations=corr,
                paired_by_seed=delta,paired_summary=paired)
    tables["analysis_settings"]=pd.DataFrame([dict(sweep=str(folder.resolve()),base=str(base.resolve()),
        status="exploratory",model="D",test="two-sided absolute permutation",correction="global BH and Holm",
        family_size=len(corr),interval="pointwise paired Student t 95%",difference="low minus full",
        fixed_conditions=str(Y))])
    for name,frame in tables.items():
        frame.to_csv(out/f"{name}.csv",encoding="utf-8-sig",index=False,na_rep="NaN")
    print("CSV 저장 완료",out,flush=True)
    figures(merged,perf,corr,paired,out/"figures")
    print(corr[["p_raw_lt_05","p_BH_lt_05","p_Holm_lt_05"]].sum().to_string())
    print(f"탐색 분석 완료 | 상관 {len(corr)}개 | 짝비교 {len(paired)}개 | {out}")
    return tables,out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep",type=Path,help="temperature_sweep/run_... 폴더")
    args=parser.parse_args()
    main(sweep=args.sweep)
