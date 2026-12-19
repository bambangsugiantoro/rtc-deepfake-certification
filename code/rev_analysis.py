"""Revision analyses for MTAP-D-26-06072 (R2, R7) from per-image scores only."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
import budget_v2 as V
MODELS=["resnet50","efficientnet_b0","clip"]
TARGETS=["B","B_c","B_jpg","B_rs","C2","C2_c","D","D_c","E","E_c"]
DELTAS=[0.05,0.10]; BUD=[100,200,300]
D=V.load("out",MODELS,TARGETS)

def regions(cal,p,c_all,evl):
    s=1-np.where(cal["y"]==1,cal["p"],1-cal["p"]); q=V.qhat(s,V.ALPHA)
    R={"unif":np.ones(len(p),bool),"src":((1-p)<=q)^(p<=q)}
    for qq in (.2,.4): R[f"q{int(qq*100)}"]=c_all>=np.quantile(c_all[evl],1-qq)
    return R

def oracle(c,w,d):
    best=np.zeros(len(c),bool)
    for g in V.GRID[::-1]:
        m=c>=g
        if m.sum()>0 and w[m].mean()<=d: best=m
        else: break
    return best  # loosest threshold set meeting delta, scanning tight->loose

def qdiag(args):
    m,t=args; d=D[m]; tg=d[t]; p,y=tg["p"],tg["y"]; c=V.conf(p); w=(p>=.5).astype(int)!=y
    cal=d["A_cal"]; evl=np.arange(len(y)); R=regions(cal,p,c,evl); rows=[]
    for dl in DELTAS:
        orc=oracle(c,w,dl)
        for name,r in R.items():
            if name=="unif": continue
            rows.append(dict(model=m,target=t,delta=dl,proposal=name,mass=r.mean(),
              err_in_Q=w[r].mean() if r.any() else np.nan,err_overall=w.mean(),
              enrichment=(w.mean()/w[r].mean()) if r.any() and w[r].mean()>0 else np.nan,
              safe_coverage=(r&~w).sum()/max((~w).sum(),1),
              oracle_release=orc.mean(),oracle_in_Q=(orc&r).sum()/max(orc.sum(),1) if orc.any() else np.nan))
    return rows

def split_job(args):
    m,t,seed,R,mode=args; d=D[m]; tg=d[t]; y=tg["y"]; p=tg["p"]
    rng=np.random.default_rng(1000*seed+7)
    if mode=="strat":
        lab,evl=[],[]
        for c in (0,1):
            ii=rng.permutation(np.where(y==c)[0]); h=len(ii)//2; lab+=list(ii[:h]); evl+=list(ii[h:])
        lab,evl=np.array(lab),np.array(evl)
    else:
        ii=rng.permutation(len(y)); h=len(ii)//2; lab,evl=ii[:h],ii[h:]
    c_all=V.conf(p); wrong=(p>=.5).astype(int)!=y
    Rg=regions(d["A_cal"],p,c_all,evl); out=[]
    for name in ("unif","src","q20"):
        reg=Rg[name]; L=lab[reg[lab]]; E=reg[evl]
        for n in BUD:
            if len(L)<n: continue
            res={dl:[] for dl in DELTAS}
            for _ in range(R):
                S=rng.choice(L,n,replace=False)
                for dl in DELTAS:
                    g=V.cert_ltt(c_all[S],wrong[S],dl,c_all[evl][E],n)
                    rel=E&(c_all[evl]>=g) if g is not None else np.zeros(len(evl),bool)
                    res[dl].append(V.ev(rel,wrong[evl]))
            for dl,v in res.items():
                v=np.array(v,float); rel,wr,a=v[:,0],v[:,1],v[:,2].astype(bool)
                out.append(dict(model=m,target=t,split=seed,mode=mode,rule=name,n=n,delta=dl,release=rel.mean(),
                  validity_all=(wr<=dl).mean(),p_release=a.mean(),wrong_share=wr[a].mean() if a.any() else 0.0))
    return out

if __name__=="__main__":
    pairs=[(m,t) for m in D for t in TARGETS if t in D[m]]
    with Pool(2) as P:
        qd=[r for rs in P.map(qdiag,pairs) for r in rs]
    pd.DataFrame(qd).to_csv("q_diagnostics.csv",index=False); print("qdiag done",flush=True)
    S=int(sys.argv[1]); R=int(sys.argv[2])
    jobs=[(m,t,s,R,mode) for m,t in pairs for s in range(S) for mode in ("strat","rand")]
    rows=[]
    with Pool(2) as P:
        for i,r in enumerate(P.imap_unordered(split_job,jobs),1):
            rows+=r
            if i%60==0: print(i,len(jobs),flush=True)
    pd.DataFrame(rows).to_csv("split_compare.csv",index=False); print("done")
