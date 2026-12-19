r"""Revision experiments (MTAP-D-26-06072) that need penultimate features.
A) feature-distance OOD score (kNN distance to source calibration features) used as the ranking score,
   certified with the same fixed-sequence test, versus Cert-LTT on detector confidence (same draws).
B) Adapt+LTT: fraction of labels used for adaptation f in {0.25, 0.5, 0.75}.
"""
import argparse, os, json
import numpy as np, pandas as pd
from multiprocessing import Pool
import budget_v2 as V
G = V.G
DELTAS = [0.05, 0.10]

def knn_score(Fs, Ft, k=10):
    a = Fs / (np.linalg.norm(Fs, axis=1, keepdims=True) + 1e-9); b = Ft / (np.linalg.norm(Ft, axis=1, keepdims=True) + 1e-9)
    out = np.empty(len(b), np.float32)
    for i in range(0, len(b), 1000):
        d = 1 - b[i:i + 1000] @ a.T
        out[i:i + 1000] = -np.partition(d, k, axis=1)[:, :k].mean(1)
    return out

def cert_gen(sc, w, d, sc_pool, n, grid):
    best = None; mm = V.m_min(d)
    for g in grid:
        if n * (sc_pool >= g).mean() < mm: continue
        m = sc >= g
        if V.cp_up(int(w[m].sum()), int(m.sum()), V.ALPHA) <= d: best = g
        else: break
    return best

def split(y, seed):
    rng = np.random.default_rng(1000 * seed + 7); lab, evl = [], []
    for c in (0, 1):
        ii = rng.permutation(np.where(y == c)[0]); h = len(ii) // 2; lab += list(ii[:h]); evl += list(ii[h:])
    return rng, np.array(lab), np.array(evl)

def job_ood(args):
    m, t, seed, R, BUD = args
    d = G["data"][m]; tg = d[t]; y, p = tg["y"], tg["p"]
    rng, lab, evl = split(y, seed)
    wrong = (p >= .5).astype(int) != y; c = V.conf(p)
    sc = G["knn"][(m, t)]
    out = []
    grid_c = V.GRID[::-1]
    grid_k = np.quantile(sc[evl], 1 - np.linspace(0.03, 1.0, 33))
    for n in [b for b in BUD if b <= len(lab) // 3]:
        res = {(r, dl): [] for r in ("conf", "knn") for dl in DELTAS}
        for _ in range(R):
            S = rng.choice(lab, n, replace=False)
            for dl in DELTAS:
                g = cert_gen(c[S], wrong[S], dl, c[evl], n, grid_c)
                rel = (c[evl] >= g) if g is not None else np.zeros(len(evl), bool)
                res[("conf", dl)].append(V.ev(rel, wrong[evl]))
                g = cert_gen(sc[S], wrong[S], dl, sc[evl], n, grid_k)
                rel = (sc[evl] >= g) if g is not None else np.zeros(len(evl), bool)
                res[("knn", dl)].append(V.ev(rel, wrong[evl]))
        for (r, dl), v in res.items():
            v = np.array(v, float); rel, wr, a = v[:, 0], v[:, 1], v[:, 2].astype(bool)
            out.append(dict(model=m, target=t, split=seed, rule="Cert-LTT-" + r, n=n, delta=dl, release=rel.mean(),
                            validity_all=(wr <= dl).mean(), p_release=a.mean(), wrong_share=wr[a].mean() if a.any() else 0.0))
    return out

def job_sweep(args):
    t, seed, R, NS, FR = args
    d = G["data"]["clip"]; tg = d[t]; y = tg["y"]; F = tg["F"]
    rng, lab, evl = split(y, seed); G["lab_cur"] = lab
    yE, pE0 = y[evl], tg["p"][evl]; out = []
    for n in [b for b in NS if b <= len(lab) // 3]:
        for f in FR:
            res = {dl: [] for dl in DELTAS}
            for _ in range(R):
                S = rng.choice(lab, n, replace=False); h = max(int(round(n * f)), 1); S1, S2 = S[:h], S[h:]
                pE2, pS2, _ = V.adapt_predict(F, S1, y, evl, S2)
                wE2 = ((pE2 >= .5).astype(int)) != yE; wS2 = ((pS2 >= .5).astype(int)) != y[S2]
                for dl in DELTAS:
                    g = V.cert_ltt(V.conf(pS2), wS2, dl, V.conf(pE2), len(S2))
                    rel = V.conf(pE2) >= g if g is not None else np.zeros(len(evl), bool)
                    res[dl].append(V.ev(rel, wE2))
            for dl, v in res.items():
                v = np.array(v, float); rel, wr, a = v[:, 0], v[:, 1], v[:, 2].astype(bool)
                out.append(dict(target=t, split=seed, frac_adapt=f, n=n, delta=dl, release=rel.mean(),
                                validity_all=(wr <= dl).mean(), p_release=a.mean(), wrong_share=wr[a].mean() if a.any() else 0.0))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, default=10); ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--targets", default="B,B_c,B_jpg,B_rs,C2,C2_c,D,D_c,E,E_c")
    a = ap.parse_args(); T = a.targets.split(",")
    G["data"] = V.load(a.out, ["resnet50", "efficientnet_b0", "clip"], T)
    G["knn"] = {}
    for m, dd in G["data"].items():
        Fs = dd["A_cal"]["F"]
        if Fs is None: print("no feats", m); continue
        for t in T:
            if t in dd and dd[t]["F"] is not None: G["knn"][(m, t)] = knn_score(Fs, dd[t]["F"])
    pairs = [k for k in G["knn"]]
    print(len(pairs), "pairs with features", flush=True)
    jobs = [(m, t, s, a.draws, [100, 200, 300]) for m, t in pairs for s in range(a.splits)]
    with Pool(a.workers) as P:
        rows = [r for rs in P.imap_unordered(job_ood, jobs) for r in rs]
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "rev_ood_splits.csv"), index=False)
    print(df.groupby(["model", "rule", "n", "delta"])[["release", "validity_all"]].mean().round(3).to_string(), flush=True)
    if "clip" in G["data"] and os.path.exists(os.path.join(a.out, "feats", "clip", "A_train.npz")):
        pinfo = json.load(open(os.path.join(a.out, "summary.json"))).get("clip_probe", {})
        z = np.load(os.path.join(a.out, "feats", "clip", "A_train.npz"), allow_pickle=True)
        idx = np.random.default_rng(0).choice(len(z["y"]), min(4000, len(z["y"])), replace=False)
        from sklearn.linear_model import LogisticRegression
        G["Xtr"], G["ytr"] = z["feat"][idx].astype(np.float32), z["y"][idx].astype(int); G["C"] = float(pinfo.get("C", 10.0))
        base = LogisticRegression(C=G["C"], max_iter=5000).fit(z["feat"].astype(np.float32), z["y"])
        G["coef"], G["icpt"] = base.coef_, base.intercept_
        tj = [(t, s, max(a.draws // 2, 10), [200, 300, 600], [0.25, 0.5, 0.75]) for t in ("B", "C2", "D", "E") if t in G["data"]["clip"] for s in range(a.splits)]
        with Pool(a.workers) as P:
            rows = [r for rs in P.imap_unordered(job_sweep, tj) for r in rs]
        df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "rev_split_sweep.csv"), index=False)
        if len(df): print(df.groupby(["target", "n", "delta", "frac_adapt"])[["release", "validity_all"]].mean().round(3).to_string(), flush=True)
    print("selesai")

if __name__ == "__main__": main()
