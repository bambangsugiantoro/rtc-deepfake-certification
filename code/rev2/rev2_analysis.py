r"""Revision-2 analyses (MTAP-D-26-06072 R1.9, R2.4): a fourth detector (DINOv2 ViT-L/14 linear probe)
and WebP / AVIF recompression conditions. Same rules, split protocol and seeds as budget_v2/budget_v3:
SCP-src, Mondrian-src, WCP, Recal-tgt, Cert-Bonf, Cert-LTT, Adapt+LTT (linear probes), RTC-src/q20/q40,
and the label-free diagnostics (AUC_dom, normalised ESS)."""
import argparse, os, json, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_v2 as V

G = V.G
DELTAS = [0.05, 0.10]
BUD = [50, 100, 200, 300, 600]
ADAPT = ("clip", "dinov2")


def adapt_predict(model, F, S1, y, evl, S2):
    from sklearn.linear_model import LogisticRegression
    P = G["probe"][model]
    Xt, yt = F[S1].astype(np.float32), y[S1]
    X = np.vstack([P["Xtr"], Xt]); Y = np.r_[P["ytr"], yt]
    w = np.r_[np.full(len(P["ytr"]), 1.0), np.full(len(yt), len(P["ytr"]) / max(len(yt), 1))]
    clf = LogisticRegression(C=P["C"], max_iter=300, warm_start=True)
    clf.coef_ = P["coef"].copy(); clf.intercept_ = P["icpt"].copy(); clf.classes_ = np.array([0, 1])
    clf.fit(X, Y, sample_weight=w)
    pr = lambda I: clf.predict_proba(F[I].astype(np.float32))[:, 1]
    return pr(evl), pr(S2)


def one_split(args):
    model, target, seed, R = args
    d = G["data"][model]; cal = d["A_cal"]; tgt = d[target]
    rng = np.random.default_rng(1000 * seed + 7)
    y = tgt["y"]; lab, evl = [], []
    for c in (0, 1):
        ii = rng.permutation(np.where(y == c)[0]); h = len(ii) // 2; lab += list(ii[:h]); evl += list(ii[h:])
    lab, evl = np.array(lab), np.array(evl)
    yE, pE = y[evl], tgt["p"][evl]; wE = (pE >= .5).astype(int) != yE; cE = V.conf(pE)
    c_all = V.conf(tgt["p"]); wrong_all = (tgt["p"] >= .5).astype(int) != y
    ys, ps = cal["y"], cal["p"]; s = 1 - np.where(ys == 1, ps, 1 - ps); q = V.qhat(s, V.ALPHA)
    qf, qr = V.qhat(s[ys == 1], V.ALPHA), V.qhat(s[ys == 0], V.ALPHA)
    out = []

    def add(rule, n, dl, vals, mass=np.nan):
        v = np.array(vals, float); rel, wr, a = v[:, 0], v[:, 1], v[:, 2].astype(bool)
        out.append(dict(model=model, target=target, split=seed, rule=rule, n=n, delta=dl, region_mass=mass,
                        release=rel.mean(), wrong_share=wr[a].mean() if a.any() else 0.0,
                        validity_all=(wr <= dl).mean(), p_release=a.mean()))
    src = {"SCP-src": ((1 - pE) <= q) ^ (pE <= q), "Mondrian-src": ((1 - pE) <= qf) ^ (pE <= qr)}
    if cal.get("F") is not None and tgt.get("F") is not None:
        wc, wt = V.domain_weights(cal["F"], tgt["F"][evl]); src["WCP"] = V.weighted_singletons(s, wc, wt, pE)
    for name, rel in src.items():
        for dl in DELTAS: add(name, 0, dl, [V.ev(rel, wE)])
    regions = {"RTC-src": ((1 - tgt["p"]) <= q) ^ (tgt["p"] <= q)}
    for qq in (0.2, 0.4):
        regions[f"RTC-q{int(qq*100)}"] = c_all >= np.quantile(c_all[evl], 1 - qq)
    pool = len(lab); do_adapt = model in G["probe"] and tgt.get("F") is not None
    for n in [b for b in BUD if b <= pool // 3]:
        acc = {(r, dl): [] for r in ("Recal-tgt", "Cert-Bonf", "Cert-LTT") + tuple(regions) + (("Adapt+LTT",) if do_adapt else ()) for dl in DELTAS}
        for _ in range(R):
            S = rng.choice(lab, n, replace=False)
            yS, pS = y[S], tgt["p"][S]; wS = (pS >= .5).astype(int) != yS; cS = V.conf(pS)
            t = V.fit_temp(pS, yS); pr = 1 / (1 + np.exp(-V.logit(pE) / t)); mr = np.maximum(pr, 1 - pr)
            if do_adapt:
                h = n // 2; S1, S2 = S[:h], S[h:]
                pE2, pS2 = adapt_predict(model, tgt["F"], S1, y, evl, S2)
                wE2 = (pE2 >= .5).astype(int) != yE; wS2 = (pS2 >= .5).astype(int) != y[S2]
            for dl in DELTAS:
                acc[("Recal-tgt", dl)].append(V.ev(mr >= 1 - dl, wE))
                g = V.cert_bonf(cS, wS, dl); acc[("Cert-Bonf", dl)].append(V.ev(cE >= g if g is not None else np.zeros(len(evl), bool), wE))
                g = V.cert_ltt(cS, wS, dl, cE, n); acc[("Cert-LTT", dl)].append(V.ev(cE >= g if g is not None else np.zeros(len(evl), bool), wE))
                if do_adapt:
                    g = V.cert_ltt(V.conf(pS2), wS2, dl, V.conf(pE2), len(S2))
                    acc[("Adapt+LTT", dl)].append(V.ev(V.conf(pE2) >= g if g is not None else np.zeros(len(evl), bool), wE2))
        # region-targeted rules: labels drawn uniformly from the label-free region inside the labelling pool
        for name, reg in regions.items():
            L = lab[reg[lab]]; Em = reg[evl]
            if len(L) == 0: continue
            for _ in range(R):
                S = rng.choice(L, min(n, len(L)), replace=False)
                for dl in DELTAS:
                    g = V.cert_ltt(c_all[S], wrong_all[S], dl, c_all[evl][Em], len(S))
                    rel = Em & (c_all[evl] >= g) if g is not None else np.zeros(len(evl), bool)
                    acc[(name, dl)].append(V.ev(rel, wE))
        for (r, dl), v in acc.items():
            if v: add(r, n, dl, v, mass=float(regions[r][evl].mean()) if r in regions else np.nan)
    return out


def diag(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    model, target = args
    d = G["data"][model]; Fs, Ft = d["A_cal"]["F"], d[target]["F"]
    if Fs is None or Ft is None: return None
    X = np.vstack([Fs, Ft]); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Z = PCA(n_components=min(50, X.shape[1]), random_state=0).fit_transform(X)
    yy = np.r_[np.zeros(len(Fs)), np.ones(len(Ft))]
    pr = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), Z, yy, cv=5, method="predict_proba")[:, 1]
    pr = np.clip(pr, 1e-4, 1 - 1e-4); w = (pr / (1 - pr))[:len(Fs)]
    return dict(model=model, target=target, domain_auc=roc_auc_score(yy, pr), ess_norm=w.sum() ** 2 / (w ** 2).sum() / len(w))


def setup_probe(out, model):
    from sklearn.linear_model import LogisticRegression
    z = np.load(os.path.join(out, "feats", model, "A_train.npz"), allow_pickle=True)
    info = json.load(open(os.path.join(out, "summary.json" if model == "clip" else "summary_dino.json"))).get(f"{model}_probe", {})
    idx = np.random.default_rng(0).choice(len(z["y"]), min(4000, len(z["y"])), replace=False)
    C = float(info.get("C", 10.0)); base = LogisticRegression(C=C, max_iter=5000).fit(z["feat"].astype(np.float32), z["y"])
    G["probe"][model] = dict(Xtr=z["feat"][idx].astype(np.float32), ytr=z["y"][idx].astype(int), C=C, coef=base.coef_, icpt=base.intercept_)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", required=True, help="model:target,target;model:target,...")
    ap.add_argument("--splits", type=int, default=20); ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--tag", default="rev2")
    a = ap.parse_args()
    spec = {}
    for part in a.pairs.split(";"):
        m, ts = part.split(":"); spec[m] = ts.split(",")
    alltg = sorted({t for ts in spec.values() for t in ts})
    G["data"] = V.load(a.out, list(spec), alltg); G["probe"] = {}
    for m in spec:
        if m in ADAPT and m in G["data"] and os.path.exists(os.path.join(a.out, "feats", m, "A_train.npz")): setup_probe(a.out, m)
    pairs = [(m, t) for m, ts in spec.items() for t in ts if m in G["data"] and t in G["data"][m]]
    jobs = [(m, t, s, a.draws) for m, t in pairs for s in range(a.splits)]
    print(len(pairs), "pairs,", len(jobs), "jobs", flush=True)
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one_split, jobs), 1):
            rows += r
            if i % 20 == 0: print(f"  {i}/{len(jobs)}", flush=True)
        dg = [r for r in pool.map(diag, pairs) if r]
    df = pd.DataFrame(rows)
    keys = ["model", "target", "rule", "n", "delta"]
    agg = df.groupby(keys).agg(region_mass=("region_mass", "mean"), release=("release", "mean"),
        release_lo=("release", lambda x: np.quantile(x, .025)), release_hi=("release", lambda x: np.quantile(x, .975)),
        wrong_share=("wrong_share", "mean"), validity_all=("validity_all", "mean"), p_release=("p_release", "mean")).reset_index()
    agg.to_csv(os.path.join(a.out, f"{a.tag}_summary.csv"), index=False)
    pd.DataFrame(dg).to_csv(os.path.join(a.out, f"{a.tag}_diag.csv"), index=False)
    print("selesai; sel dengan validity < 0.95:", int((agg[agg.n > 0].validity_all < 0.95).sum()), "dari", int((agg.n > 0).sum()))


if __name__ == "__main__":
    main()
